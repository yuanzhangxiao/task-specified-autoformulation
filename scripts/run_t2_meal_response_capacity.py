"""Compare bounded smooth meal-response laws on matched public training rotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_history_revision as prior
from scripts import t2_meal_local_response as local
from scripts import t2_meal_shape_audit as audit
from scripts import t2_meal_state_feedback as feedback

DEFAULT = prior.DEFAULT.parent / "t2-meal-capacity-audit-20261201"
OPTIONS = ("parent", "meal_feedback", *(str(n) for n in local.SIZES))


def forecast(k, ep, row):
    inputs = prior.seq.forecast_inputs(row)
    if k == "parent":
        return prior.seq.predict(ep, inputs)
    if k == "meal_feedback":
        return feedback.predict(ep, inputs)
    return local.predict(ep, inputs)


def measure(row, pred, var):
    return audit.shape_event(
        row["time"], row["inputs"][prior.base.MEAL], row["targets"], pred, var
    )


def select(scores, sd):
    """Protect three targets and prioritize schedules meeting the complete checklist."""
    rank = {}
    for name in OPTIONS:
        if any(
            v[name]["target_nmse"][k] > v["parent"]["target_nmse"][k] + 1e-12
            for v in scores.values()
            for k in prior.base.TARGETS
        ):
            continue
        s = scores["selection"][name]
        rank[name] = (
            -len(s["all_meal_checks_matched"]),
            -sum(v["matched"] for v in s["checks"].values()),
            prior.seq.metrics.meal.selection_score(s, sd),
            OPTIONS.index(name),
        )
    return min(rank, key=rank.get)


def run(root: Path, dest: Path):
    rows = prior.base.load_rows()
    source = sealed_read(root / "summary.json")
    source_plan = sealed_read(root / "plan.json")
    if source["plan"] != source_plan["artifact_sha256"] or source_plan[
        "training_sha256"
    ] != content_sha256(rows):
        raise ValueError("Training cohort or source plan changed")
    active_plan = prior.plan_for(rows, sealed_read(prior.seq.DEFAULT / "model.json"))
    if active_plan != {k: v for k, v in source_plan.items() if k != "artifact_sha256"}:
        raise ValueError("Parent code or training protocol changed")
    panels = prior.panels(set(rows)) | {
        "full": {k + "_ids": sorted(rows) for k in ("fit", "selection", "assessment")}
    }
    files = (
        Path(__file__),
        Path(local.__file__),
        Path(feedback.__file__),
        Path(audit.__file__),
        Path(prior.__file__),
        Path(local.hist.__file__),
    )
    plan = sealed_write(
        dest / "plan.json",
        {
            "prior": source["artifact_sha256"],
            "training": source_plan["training_sha256"],
            "panels": panels,
            "sizes": list(local.SIZES),
            "code": {p.name: prior.seq.metrics.prior._hash(p) for p in files},
            "selection": (
                "Protect each target on fit and selection. Maximize "
                "complete meal matches, then checks passed, then minimize shape loss."
            ),
            "interpretation": (
                "Adaptive training-only control. Two ridge solves per basis size. "
                "Fixed regularization and reused training folds."
            ),
        },
    )
    models, choices = {}, {}
    for key, roles in panels.items():
        rec = sealed_read(root / "parents" / (key + ".json"))
        if rec["artifact_sha256"] != source["folds"][key]["endpoints"]["parent"] or set(
            rec["value"]["parent"]["fit_ids"]
        ) != set(roles["fit_ids"]):
            raise ValueError("Parent or fitting events differ from registered panel")
        parent = rec["value"]
        var = {n: v**2 for n, v in parent["parent"]["scales"].items()}
        fitrows = [rows[i] for i in roles["fit_ids"]]
        eps = {"parent": parent}
        hashes = {"parent": rec["artifact_sha256"]}
        for n in OPTIONS[1:]:
            r = prior.cached(
                dest / "fits" / key / (n + ".json"),
                {
                    "plan": plan["artifact_sha256"],
                    "parent": hashes["parent"],
                    "family": n,
                },
                lambda n=n, parent=parent, fitrows=fitrows: feedback.fit(
                    parent, fitrows
                )
                if n == "meal_feedback"
                else local.fit(parent, fitrows, int(n)),
            )
            eps[n] = r["value"]
            hashes[n] = r["artifact_sha256"]

        def decision(roles=roles, eps=eps, var=var):
            scores = {
                role: {
                    n: audit.shape_summary(
                        {
                            i: measure(rows[i], forecast(n, ep, rows[i]), var)
                            for i in roles[role + "_ids"]
                        }
                    )
                    for n, ep in eps.items()
                }
                for role in ("fit", "selection")
            }
            return {"selected": select(scores, var["I"] ** 0.5), "scores": scores}

        choices[key] = prior.cached(
            dest / "choices" / (key + ".json"),
            hashes | {"plan": plan["artifact_sha256"]},
            decision,
        )
        models[key] = eps
    lock = sealed_write(
        dest / "choices.json", {k: v["artifact_sha256"] for k, v in choices.items()}
    )
    winner = choices["full"]["value"]["selected"]
    model = sealed_write(
        dest / "model.json",
        {
            "plan": plan["artifact_sha256"],
            "family": winner,
            "endpoint": models["full"][winner],
            "choices": lock["artifact_sha256"],
        },
    )
    result = {}
    for role in ("full", "assessment"):
        events = {n: {} for n in (*OPTIONS, "selected")}
        curves = {}
        for key, roles in panels.items():
            if (role == "full") != (key == "full"):
                continue
            var = {
                n: v**2 for n, v in models[key]["parent"]["parent"]["scales"].items()
            }
            chosen = choices[key]["value"]["selected"]
            for i in roles["assessment_ids"]:
                row = rows[i]

                def build(row=row, key=key, chosen=chosen, var=var, i=i):
                    p = {
                        n: {k: y.tolist() for k, y in forecast(n, ep, row).items()}
                        for n, ep in models[key].items()
                    }
                    p["selected"] = p[chosen]
                    return {
                        "observed": row["targets"],
                        "inputs": row["inputs"],
                        "fold": key,
                        "time": row["time"],
                        "event": i,
                        "variances": var,
                        "selected": chosen,
                        "predictions": p,
                    }

                r = prior.cached(
                    dest / "curves" / role / (i + ".json"),
                    {"choices": lock["artifact_sha256"], "role": role, "id": i},
                    build,
                )
                curves[i] = r["artifact_sha256"]
                for n, p in r["value"]["predictions"].items():
                    events[n][i] = measure(row, p, var)
        if set(curves) != set(rows):
            raise ValueError("Incomplete assessment")
        result[role] = {
            "curves": curves,
            "metrics": {n: audit.shape_summary(v) for n, v in events.items()},
            "events": events,
        }
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "model": model["artifact_sha256"],
            "winners": {k: v["value"]["selected"] for k, v in choices.items()},
            **result,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=prior.DEFAULT)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    with _lock(args.output):
        summary = run(args.source, args.output)
    print(summary["winners"])
