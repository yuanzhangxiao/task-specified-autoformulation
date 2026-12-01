"""Fit late-response constraints in the existing 96-center meal-response model."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_response_capacity as capacity
from scripts.run_t2_meal_shape_revision import older

DEFAULT = capacity.DEFAULT.parent / "t2-meal-recovery-constraints-20261201"
OPTIONS = ("parent", "fixed96", "constrained96")


def select(scores: dict, sd: float) -> dict:
    """Protect each target and rank by whole-event and individual feature matches."""
    ranks, failures, loss = {}, {}, {}
    for name in OPTIONS:
        errors = [
            f"{role}.{k}"
            for role, v in scores.items()
            for k in capacity.prior.base.TARGETS
            if v[name]["target_nmse"][k] > v["parent"]["target_nmse"][k] + 1e-12
        ]
        m = scores["selection"][name]
        loss[name] = capacity.prior.seq.metrics.meal.selection_score(m, sd)
        ranks[name] = (
            -len(m["all_meal_checks_matched"]),
            -sum(x["matched"] for x in m["checks"].values()),
            loss[name],
            OPTIONS.index(name),
        )
        failures[name] = errors
    eligible = [n for n in OPTIONS if not failures[n]]
    return {
        "selected": min(eligible, key=ranks.__getitem__),
        "guard_failures": failures,
        "shape_score": loss,
        "shape_only": min(OPTIONS, key=ranks.__getitem__),
        "nmse_only": min(OPTIONS, key=lambda n: scores["selection"][n]["nmse"]),
    }


def plan_for(root: Path, dest: Path, rows: dict):
    from scripts import t2_meal_constrained_recovery as calibration

    original = sealed_read(root / "summary.json")
    baseline = older(root / "plan.json", original["plan"])
    prior_choices = older(root / "choices.json", original["choices"])
    panels = capacity.prior.panels(set(rows)) | {
        "full": {
            role + "_ids": sorted(rows) for role in ("fit", "selection", "assessment")
        }
    }
    if (
        baseline["training"] != content_sha256(rows)
        or baseline["panels"] != panels
        or set(prior_choices) - {"artifact_sha256"} != set(panels)
    ):
        raise ValueError("Earlier study used another training cohort or panels")
    sources = (
        Path(__file__),
        Path(calibration.__file__),
        Path(capacity.__file__),
        Path(capacity.local.__file__),
        Path(capacity.audit.__file__),
    )
    digest = capacity.prior.seq.metrics.prior._hash
    for p in sources[2:]:
        if digest(p) != baseline["code"][p.name]:
            raise ValueError("Capacity screening code changed")
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-fixed-meal-capacity-constrained-recovery-1",
            "prior_summary": original["artifact_sha256"],
            "prior_plan": original["plan"],
            "training": baseline["training"],
            "panels": panels,
            "families": list(OPTIONS),
            "code": {p.name: digest(p) for p in sources},
            "selection": (
                "Protect target NMSE on fitting and selection events. "
                "On selection, maximize meals passing all checks, then the "
                "number of checks passed, then minimize prior meal shape loss."
            ),
            "interpretation": (
                "Adaptive reuse of the training schedules and all-training "
                "diagnostics. Additional constrained calibration uses the "
                "same 96 centers. Full replay is descriptive."
            ),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    return plan, original, prior_choices


def check_fixed(original: dict, new: dict, ids: list[str]) -> None:
    """Keep the feature geometry and underlying parent fixed during calibration."""
    if (
        set(original["fit_ids"]) != set(ids)
        or original["size"] != 96
        or any(
            original[k] != new[k]
            for k in ("centers", "width", "scale", "size", "reference", "fit_ids")
        )
        or any(len(original[k]) != len(new[k]) for k in ("alpha", "beta"))
    ):
        raise ValueError("Changed fitting cohort or model capacity")
    if "constraint_audit" not in new:
        raise ValueError("Expected a documented constrained calibration")


def panel_fit(
    root: Path, dest: Path, name: str, rows: dict, plan: dict, choices_hash: str
):
    from scripts import t2_meal_constrained_recovery as calibration

    roles = plan["panels"][name]
    old = older(root / "choices" / f"{name}.json", choices_hash)
    source = older(root / "fits" / name / "96.json", old["inputs"]["96"])
    if (
        old["inputs"]["plan"] != plan["prior_plan"]
        or source["inputs"]["plan"] != plan["prior_plan"]
    ):
        raise ValueError("Prior choice does not belong to the campaign")
    before = source["value"]
    fitrows = [rows[i] for i in roles["fit_ids"]]
    check_ids = sorted(before["fit_ids"])
    if check_ids != sorted(roles["fit_ids"]):
        raise ValueError("Invalid fixed96 fitting history")
    fit = capacity.prior.cached(
        dest / "fits" / name / "constrained96.json",
        {"plan": plan["artifact_sha256"], "original": source["artifact_sha256"]},
        lambda: calibration.fit(before, fitrows),
    )
    after = fit["value"]
    check_fixed(before, after, roles["fit_ids"])
    var = {n: v**2 for n, v in before["reference"]["parent"]["scales"].items()}
    models = {"parent": before["reference"], "fixed96": before, "constrained96": after}
    dep = {
        "prior_choice": choices_hash,
        "fit": fit["artifact_sha256"],
        "plan": plan["artifact_sha256"],
    }
    path = dest / "choices" / f"{name}.json"
    if path.exists():
        saved = sealed_read(path)
        if saved["identity"] != dep:
            raise ValueError("Different models used in choices")
        return models, saved
    scores = {}
    for role in ("fit", "selection"):
        old_metrics = old["value"]["scores"][role]
        scores[role] = {"parent": old_metrics["parent"], "fixed96": old_metrics["96"]}
        scores[role]["constrained96"] = capacity.audit.shape_summary(
            {
                i: capacity.measure(
                    rows[i], capacity.forecast("96", after, rows[i]), var
                )
                for i in roles[role + "_ids"]
            }
        )
    return models, sealed_write(
        path,
        roles
        | select(scores, var["I"] ** 0.5)
        | {
            "identity": dep,
            "panel": name,
            "variances": var,
            "fit_metrics": scores["fit"],
            "selection_metrics": scores["selection"],
        },
    )


def evaluate(
    root: Path,
    dest: Path,
    role: str,
    rows: dict,
    source: dict,
    fits: dict,
    decisions: dict,
) -> tuple[dict, dict]:
    """Score each event, keeping the earlier capacity selection as a comparison."""
    curves, events = {}, {n: {} for n in (*OPTIONS, "capacity_selected", "selected")}
    for key, decision in decisions.items():
        if (key == "full") != (role == "full"):
            continue
        for i in decision["assessment_ids"]:
            baseline = older(
                root / "curves" / role / f"{i}.json", source[role]["curves"][i]
            )
            old = baseline["value"]
            if (
                old["fold"] != key
                or old["event"] != i
                or old["observed"] != rows[i]["targets"]
                or old["time"] != rows[i]["time"]
                or old["inputs"] != rows[i]["inputs"]
                or old["variances"] != decision["variances"]
                or i in curves
            ):
                raise ValueError("Previous event, observation or cohort differs")
            identity = {
                "baseline": baseline["artifact_sha256"],
                "decision": decision["artifact_sha256"],
            }
            path = dest / "curves" / role / f"{i}.json"
            if path.exists():
                curve = sealed_read(path)
                if curve["identity"] != identity:
                    raise ValueError("Decisions differ from curve receipt")
            else:
                pred = {
                    n: old["predictions"][k]
                    for n, k in (
                        ("parent", "parent"),
                        ("fixed96", "96"),
                        ("capacity_selected", "selected"),
                    )
                }
                pred["constrained96"] = {
                    n: y.tolist()
                    for n, y in capacity.forecast(
                        "96", fits[key]["constrained96"], rows[i]
                    ).items()
                }
                chosen = decision["selected"]
                pred["selected"] = pred[chosen]
                curve = sealed_write(
                    path,
                    {
                        **{
                            k: old[k]
                            for k in (
                                "event",
                                "fold",
                                "observed",
                                "inputs",
                                "time",
                                "variances",
                            )
                        },
                        "role": role,
                        "selected": chosen,
                        "identity": identity,
                        "predictions": pred,
                    },
                )
            curves[i] = curve["artifact_sha256"]
            for n, p in curve["predictions"].items():
                events[n][i] = capacity.measure(rows[i], p, decision["variances"])
    if set(curves) != set(rows):
        raise ValueError("Missing training assessment event")
    return curves, {
        n: {"metrics": capacity.audit.shape_summary(v), "events": v}
        for n, v in events.items()
    }


def run(root: Path, dest: Path) -> dict:
    rows = capacity.prior.base.load_rows()
    plan, original, prior_choices = plan_for(root, dest, rows)
    models, decisions = {}, {}
    for key in plan["panels"]:
        models[key], decisions[key] = panel_fit(
            root, dest, key, rows, plan, prior_choices[key]
        )
    lock = sealed_write(
        dest / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {k: d["artifact_sha256"] for k, d in decisions.items()},
        },
    )
    chosen = decisions["full"]["selected"]
    model = sealed_write(
        dest / "model.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "family": chosen,
            "endpoint": models["full"][chosen],
        },
    )
    curves, data = {}, {}
    for role in ("assessment", "full"):
        curves[role], data[role] = evaluate(
            root, dest, role, rows, original, models, decisions
        )
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": lock["artifact_sha256"],
            "model": model["artifact_sha256"],
            "folds": decisions,
            "curves": curves,
            **data,
            "adaptive_training_reuse": True,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=capacity.DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.source, args.output)
    print({k: v["selected"] for k, v in result["folds"].items()})
