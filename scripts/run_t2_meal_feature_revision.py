"""Use meal feature errors within each fold to select a causal response revision."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import refit_t2_compact_meal as grouping
from scripts import refit_t2_selected_meal_models as earlier
from scripts import run_t2_compact_meal as trial
from scripts import t2_meal_feature_revision as model

DEFAULT = earlier.DEFAULT.parent / "t2-meal-feature-revision-20261201"
prior = earlier.prior
CHECKS = ("timing", "rise", "endpoint", "late_change", "peak_list")
EPS = 1e-12


def missing(ev: dict) -> list[str]:
    """List failures under the all-prominent-peak checklist for one meal."""
    if not ev["meal_count"]:
        return []
    flags = ev["checks"] | {"peak_list": ev["all_prominent_peaks"]}
    return [k for k in CHECKS if flags.get(k) is False]


def diagnose(events: dict) -> dict:
    return {i: missing(e) for i, e in events.items() if e["meal_count"]}


def nominate(diagnostics: dict) -> list[str]:
    """Try a group of causal filters only if development meals miss its features."""
    issues = {
        k for role in diagnostics.values() for values in role.values() for k in values
    }
    fast = bool({"timing", "rise", "peak_list"} & issues)
    slow = bool({"endpoint", "late_change"} & issues)
    return [
        m
        for m, active in (("peak", fast), ("recovery", slow), ("joint", fast and slow))
        if active
    ]


def predict(name: str, ep: dict, row: dict) -> dict:
    data = prior.seq.forecast_inputs(row)
    return (earlier.local.predict if name == "baseline" else model.predict)(ep, data)


def scores(name: str, ep: dict, rows: list[dict], variances: dict) -> dict:
    return {
        r["trajectory_id"]: trial.measure(r, predict(name, ep, r), variances)
        for r in rows
    }


def score_table(events: dict, rows: list[dict]) -> dict:
    group = grouping.aggregate_groups({r["trajectory_id"]: r for r in rows}, events)
    meal = group["meal_only"]
    strict = len(meal["complete_with_peaks"])
    missed = sum(
        len(missing(events[r["trajectory_id"]]))
        for r in rows
        if not np.any(r["inputs"][prior.base.INFUSION])
    )
    return {
        "target_nmse": group["all"]["target_nmse"],
        "nmse": group["all"]["nmse"],
        "complete": strict,
        "meal_only_count": meal["meal_events"],
        "failed_checks": missed,
        "meal_nmse": meal["nmse"],
    }


def select(table: dict, guards: dict) -> tuple[str, dict]:
    """Protect each target and rank whole-meal success on the selection cohort."""
    reasons = {}
    for n, pair in table.items():
        reasons[n] = [
            f"{role}.{k}"
            for role in ("fit", "selection")
            for k in prior.base.TARGETS
            if pair[role]["target_nmse"][k]
            > max(guards[role][k], table["baseline"][role]["target_nmse"][k]) + EPS
        ]
        if pair["selection"]["nmse"] > table["baseline"]["selection"]["nmse"] + EPS:
            reasons[n].append("selection.mean_nmse")

    def key(n):
        s = table[n]["selection"]
        return (-s["complete"], s["failed_checks"], s["meal_nmse"], n != "baseline", n)

    return min((n for n in table if not reasons[n]), key=key), reasons


def register(dest: Path, rows: dict):
    root = earlier.DEFAULT
    old = sealed_read(root / "plan.json")
    families = sealed_read(root / "endpoints.json")
    source = sealed_read(earlier.capacity.DEFAULT / "plan.json")
    choices = sealed_read(earlier.capacity.DEFAULT / "choices.json")
    panels = prior.panels(set(rows))
    if (
        old["training"] != content_sha256(rows)
        or old["source_plan"] != source["artifact_sha256"]
        or old["source_choices"] != choices["artifact_sha256"]
        or families["plan"] != old["artifact_sha256"]
        or old["panels"] != panels
    ):
        raise ValueError(
            "Changed registered training cohorts, family or parent choices"
        )
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-meal-feature-revision-1",
            "training": old["training"],
            "old_plan": old["artifact_sha256"],
            "family12_endpoints": families["artifact_sha256"],
            "original_selection": choices["artifact_sha256"],
            "panels": panels,
            "code": {
                Path(m.__file__).name: prior.seq.metrics.prior._hash(Path(m.__file__))
                for m in (
                    model,
                    trial,
                    earlier,
                    grouping,
                    earlier.local,
                    prior,
                    prior.base.ode,
                )
            }
            | {"runner": prior.seq.metrics.prior._hash(Path(__file__))},
            "families": list(model.MODES),
            "anchors": list(model.ANCHORS),
            "ridge": model.PENALTIES,
            "budget": (
                "Each candidate gets two regularized fits per cohort. "
                "Reference parents and capacities are frozen."
            ),
            "selection": (
                "Protect each target relative to the worse of the local "
                "and sequence parents on each cohort. Selection mean NMSE "
                "must be within the baseline. Rank by complete meal-only "
                "events, failed checks, and meal NMSE; ties favor baseline."
            ),
            "refit": (
                "Refit the selected specification on the eight fitting and four "
                "selection events and freeze all folds before omitted scoring."
            ),
            "evidence": (
                "Fast filters for peak time, rise or peak list failures. "
                "Slow filters for endpoint or final-hour failures. Offer "
                "both when both groups fail in development."
            ),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    return plan, families, source, choices


def prepare_fold(key, rows, dest, plan, families, source, choices):
    panel = plan["panels"][key]
    ids = earlier.refit_ids(panel)
    size, old, oldhash = earlier.old_selection(
        key, earlier.capacity.DEFAULT, choices, source
    )
    info = families["folds"][key]
    new = sealed_read(earlier.DEFAULT / "fits" / key / "family12.json")
    if (
        new["artifact_sha256"] != info["endpoints"]["family12"]
        or info["fit12_ids"] != ids
        or set(new["value"]["fit_ids"]) != set(ids)
        or info["old"] != oldhash
        or int(size) != info["size"]
        or sorted(old["fit_ids"]) != sorted(panel["fit_ids"])
    ):
        raise ValueError("Refit reference differs from recorded fold")
    var = info["variances"]
    roles = {
        role: [rows[i] for i in panel[role + "_ids"]] for role in ("fit", "selection")
    }
    deps = {
        "plan": plan["artifact_sha256"],
        "original8": oldhash,
        "family12": new["artifact_sha256"],
    }

    def decide():
        before = {
            role: scores("baseline", old, cohort, var) for role, cohort in roles.items()
        }
        evidence = {role: diagnose(v) for role, v in before.items()}
        table = {"baseline": {r: score_table(v, roles[r]) for r, v in before.items()}}
        parent = old["reference"]
        guards = {
            r: trial.aggregate(
                {
                    row["trajectory_id"]: trial.measure(
                        row,
                        prior.seq.predict(parent, prior.seq.forecast_inputs(row)),
                        var,
                    )
                    for row in cohort
                }
            )["target_nmse"]
            for r, cohort in roles.items()
        }
        for mode in nominate(evidence):
            for anchor in model.ANCHORS:
                for penalty in model.PENALTIES:
                    n = ".".join([mode, anchor, penalty])
                    fitted = prior.cached(
                        dest / "fits" / key / (n + ".json"),
                        deps | {"family": n},
                        lambda mode=mode, anchor=anchor, penalty=penalty: model.fit(
                            old, roles["fit"], mode, anchor, penalty
                        ),
                    )
                    table[n] = {
                        r: score_table(scores(n, fitted["value"], cohort, var), cohort)
                        for r, cohort in roles.items()
                    }
        winner, failed = select(table, guards)
        return {
            "selected": winner,
            "size": int(size),
            "evidence": evidence,
            "families": nominate(evidence),
            "scores": table,
            "guard_failures": failed,
            "target_limits": guards,
            **panel,
            "variances": var,
        }

    choice = prior.cached(dest / "decisions" / (key + ".json"), deps, decide)
    winner = choice["value"]["selected"]

    def refit():
        if winner == "baseline":
            return new["value"]
        return model.fit(new["value"], [rows[i] for i in ids], *winner.split("."))

    chosen = prior.cached(
        dest / "models" / (key + ".json"),
        deps | {"decision": choice["artifact_sha256"]},
        refit,
    )
    return choice, chosen, new["value"]


def run(dest: Path) -> dict:
    rows = prior.base.load_rows()
    plan, families, source, choices = register(dest, rows)
    options = {
        k: prepare_fold(k, rows, dest, plan, families, source, choices)
        for k in plan["panels"]
    }
    lock = sealed_write(
        dest / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {k: v[0]["artifact_sha256"] for k, v in options.items()},
            "endpoints": {k: v[1]["artifact_sha256"] for k, v in options.items()},
        },
    )
    # No omitted responses enter diagnostics, fits, selection, refits or this lock.
    events = {arm: {} for arm in ("baseline", "revised")}
    curves = {}
    for key, (choice, ep, old) in options.items():
        d = choice["value"]
        for i in d["assessment_ids"]:
            row = rows[i]
            path = dest / "curves" / (i + ".json")
            payload = {
                n: {k: a.tolist() for k, a in predict(name, endpoint, row).items()}
                for n, name, endpoint in (
                    ("baseline", "baseline", old),
                    ("revised", d["selected"], ep["value"]),
                )
            }
            rec = sealed_write(
                path,
                {
                    "choices": lock["artifact_sha256"],
                    "event": i,
                    "fold": key,
                    "time": row["time"],
                    "observed": row["targets"],
                    "predictions": payload,
                    "inputs": row["inputs"],
                    "variances": d["variances"],
                },
            )
            curves[i] = rec["artifact_sha256"]
            for n, pred in payload.items():
                events[n][i] = trial.measure(row, pred, d["variances"])
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "folds": {k: v[0]["value"] for k, v in options.items()},
            "curves": curves,
            "events": events,
            "metrics": {
                n: grouping.aggregate_groups(rows, ev) for n, ev in events.items()
            },
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    with _lock(args.output):
        summary = run(args.output)
    print({k: v["selected"] for k, v in summary["folds"].items()})
    print(
        {
            n: (len(v["meal_only"]["complete_with_peaks"]), v["meal_only"]["nmse"])
            for n, v in summary["metrics"].items()
        }
    )
