"""Compare causal meal-response revisions in four disjoint training-event rotations."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_sequence_revision as seq
from scripts import t2_insulin_undershoot_fits as base

DEFAULT = seq.DEFAULT.parent / "t2-meal-history-revision-20261130"
GROUPS = ((3, 6, 7, 15), (1, 9, 11, 13), (2, 5, 10, 12), (0, 4, 8, 14))
CANDIDATES = (
    "parent",
    "linear_memory",
    "history_interaction",
    "history_joint",
    "transit",
)
PARENT_BUDGET = 1200
BUDGET = 480


def panels(ids: set[str]) -> dict:
    """Hold each training event out once, including all shifted 90 g copies together."""
    groups = [[f"train_{k:03d}" for k in g] for g in GROUPS]
    all_ids = [i for group in groups for i in group]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(ids):
        raise ValueError("Unexpected training events for registered schedule groups")
    return {
        f"fold{i}": {
            "fit_ids": sorted(groups[(i + 1) % 4] + groups[(i + 2) % 4]),
            "selection_ids": sorted(groups[(i + 3) % 4]),
            "assessment_ids": sorted(group),
        }
        for i, group in enumerate(groups)
    }


def cached(path: Path, inputs: dict, builder: Callable[[], dict]) -> dict:
    """Resume a completed numerical step only with identical dependencies."""
    if path.exists():
        record = sealed_read(path)
        if record["inputs"] != inputs:
            raise ValueError(f"Checkpoint dependencies changed: {path}")
        return record
    return sealed_write(path, {"inputs": inputs, "value": builder()})


def parent_endpoint(rows: list[dict], dest: Path, panel: str, digest: str) -> dict:
    """Build the fixed-gain parent, including a pulse if supported by the fit events."""
    fitted = base.basal.fit(rows, "basal", 0, PARENT_BUDGET)
    _, calibration = base.fasting_references(rows)
    parent = fitted | {
        "family": "glucose_suppression",
        "fasting_glucose": calibration["fasting_glucose"],
        "glucose_calibration": calibration,
        "parameters": fitted["parameters"] | {"suppression_gain": 1.0},
    }
    variances = {k: v**2 for k, v in fitted["scales"].items()}
    lock = seq.choose(panel, parent, rows, rows, variances, digest, dest / "parents")
    return seq._model_for_policy(parent, lock, "ordered")


def predict(name: str, endpoint: dict, row: dict) -> dict:
    """The forecaster receives only target initial values and supplied histories."""
    from scripts import t2_meal_history_fits as history
    from scripts import t2_meal_transit_revision as transit

    allowed = seq.forecast_inputs(row)
    if name == "parent":
        return seq.predict(endpoint, allowed)
    if name == "transit":
        return transit.predict(endpoint, allowed)
    return history.predict(endpoint, allowed)


def fit_model(name: str, parent: dict, rows: list[dict]) -> dict:
    from scripts import t2_meal_history_fits as history
    from scripts import t2_meal_transit_revision as transit

    if name not in CANDIDATES[1:]:
        raise ValueError(f"Unregistered family {name}")
    if name == "transit":
        return transit.fit(parent, rows, budget=BUDGET)
    return history.fit(parent, rows, name, budget=BUDGET)


def score_row(row: dict, pred: dict, variances: dict, basal: float) -> dict:
    """Score complete rollouts and summarize the magnitude, timing and late response."""
    t, obs, u = row["time"], row["targets"], row["inputs"]
    result = seq.metrics.meal.event_metrics(t, u[base.MEAL], obs, pred, variances)
    result.update(
        seq.metrics.fasting_metrics(
            t, u[base.MEAL], u[base.INFUSION], obs["I"], pred["I"]
        )
    )
    result["sequence"] = seq.generic.ordered_excursion(
        t, obs["I"], pred["I"], basal, seq.TOLERANCE
    )
    result["max_abs_error"] = {
        n: float(np.max(np.abs(np.asarray(pred[n]) - obs[n]))) for n in base.TARGETS
    }
    if result["meal_count"]:
        start = int(np.searchsorted(t, result["onset_min"]))
        for label, series in (("observed", obs["I"]), ("predicted", pred["I"])):
            result[label]["interior_peaks"] = len(
                find_peaks(series[start:], prominence=10)[0]
            )
    return result


def aggregate(events: dict) -> dict:
    """Compute equal-event and meal-specific metrics with their denominators."""
    main = seq.metrics.summarize_events(events)
    sequences = [
        m["sequence"] for m in events.values() if m["sequence"]["observed_sequence"]
    ]
    meal = [m for m in events.values() if m["meal_count"]]
    main["observed_sequences"] = len(sequences)
    main["captured_sequences"] = sum(int(s["predicted_sequence"]) for s in sequences)
    main["interior_peak_count_matches"] = sum(
        e["observed"]["interior_peaks"] == e["predicted"]["interior_peaks"]
        for e in meal
    )
    return main


def choose(metrics: dict, insulin_sd: float) -> dict:
    """Protect target NMSE on selection events and minimize meal shape loss."""
    ref = metrics["parent"]
    losses = {
        name: seq.metrics.meal.selection_score(v, insulin_sd)
        for name, v in metrics.items()
    }
    guard = {
        name: [
            k
            for k in base.TARGETS
            if v["target_nmse"][k] > ref["target_nmse"][k] + 1e-12
        ]
        + (["overall"] if v["nmse"] > ref["nmse"] + 1e-12 else [])
        for name, v in metrics.items()
    }
    eligible = [n for n in CANDIDATES if n in metrics and not guard[n]]
    return {
        "selected": min(eligible, key=losses.__getitem__),
        "guard_failures": guard,
        "shape_only": min(losses, key=losses.__getitem__),
        "nmse_only": min(metrics, key=lambda n: metrics[n]["nmse"]),
        "shape_score": losses,
    }


def plan_for(rows: dict, source: dict) -> dict:
    from scripts import t2_meal_history_fits as history
    from scripts import t2_meal_transit_revision as transit

    files = [
        Path(__file__),
        *[
            Path(mod.__file__)
            for mod in (
                seq,
                base,
                base.basal,
                base.ode,
                seq.metrics,
                seq.metrics.meal,
                seq.generic,
                seq.nomination,
                history,
                transit,
            )
        ],
    ]
    return {
        "protocol": "t2-meal-schedule-revision-1",
        "training_sha256": content_sha256(rows),
        "full_parent": source["artifact_sha256"],
        "code": {p.name: seq.metrics.prior._hash(p) for p in files},
        "panels": panels(set(rows)),
        "families": list(CANDIDATES),
        "basal_fit_budget": PARENT_BUDGET,
        "revision_fit_budget": BUDGET,
        "parent_rule": (
            "Fit basal coefficients on eight fit events from the default start. "
            "Fix suppression gain at 1 and apply the preceding ordered-excursion "
            "rule on these eight events."
        ),
        "selection": (
            "Rank by mean of joint NMSE and squared normalized meal peak-time, "
            "rise and late-change MAEs. Require all three target NMSEs and "
            "overall NMSE no worse than parent within 1e-12. Break ties by "
            "family registration order. Weight events equally."
        ),
        "secondary_peaks": (
            "Count interior post-meal insulin peaks of prominence at least 10 pmol/L."
        ),
        "full_fit": (
            "Apply the same selection rule on all 16 fit events with the "
            "archived full-training parent. This estimate is descriptive."
        ),
        "official_validation_accessed": False,
        "test_accessed": False,
    }


def fit_panel(
    dest: Path, key: str, panel: dict, rows: dict, source: dict, digest: str
) -> tuple[dict, dict]:
    """Fit on the registered cohort and lock the independent selection decision."""
    fit = [rows[k] for k in panel["fit_ids"]]
    parent_lock = cached(
        dest / "parents" / f"{key}.json",
        {"plan": digest, "panel": key, "fit_ids": panel["fit_ids"]},
        lambda: source["endpoint"]
        if key == "full"
        else parent_endpoint(fit, dest, key, digest),
    )
    parent = parent_lock["value"]
    variances = {k: v**2 for k, v in parent["parent"]["scales"].items()}
    if set(parent["parent"]["fit_ids"]) != set(panel["fit_ids"]):
        raise ValueError("Parent fitted on different events")
    models = {"parent": parent}
    endpoints = {"parent": parent_lock["artifact_sha256"]}
    for name in CANDIDATES[1:]:
        result = cached(
            dest / "fits" / key / f"{name}.json",
            {"plan": digest, "parent": parent_lock["artifact_sha256"], "family": name},
            lambda name=name: fit_model(name, parent, fit),
        )
        models[name] = result["value"]
        if (
            set(models[name]["fit_ids"]) != set(panel["fit_ids"])
            or models[name]["budget"] != BUDGET
            or not 0 < models[name]["nfev"] <= BUDGET
        ):
            raise ValueError("Candidate fit used different events or exceeded its cap")
        endpoints[name] = result["artifact_sha256"]
    path = dest / "decisions" / f"{key}.json"
    if path.exists():
        prior = sealed_read(path)
        if prior["plan"] != digest or prior["endpoints"] != endpoints:
            raise ValueError("Selection dependencies changed")
        return models, prior
    metrics = {}
    for name, ep in models.items():
        select_scores = {
            k: score_row(
                rows[k],
                predict(name, ep, rows[k]),
                variances,
                parent["parent"]["basal_level"],
            )
            for k in panel["selection_ids"]
        }
        metrics[name] = aggregate(select_scores)
    record = sealed_write(
        path,
        panel
        | {
            "plan": digest,
            "panel": key,
            "endpoints": endpoints,
            "variances": variances,
            "selection_metrics": metrics,
            **choose(metrics, variances["I"] ** 0.5),
        },
    )
    return models, record


def assess_panel(
    dest: Path, role: str, key: str, rows: dict, models: dict, decision: dict
):
    """Record every curve once, alongside fit-only scales and the frozen decision."""
    selected = decision["selected"]
    curves = {}
    events = {n: {} for n in (*CANDIDATES, "selected")}
    var = decision["variances"]
    for k in decision["assessment_ids"]:
        row = rows[k]
        inputs = {"decision": decision["artifact_sha256"], "event": k}

        def make(row=row, k=k):
            forecasts = {
                name: {
                    n: np.asarray(a).tolist() for n, a in predict(name, ep, row).items()
                }
                for name, ep in models.items()
            }
            forecasts["selected"] = forecasts[selected]
            return {
                "event": k,
                "fold": key,
                "role": role,
                "selected": selected,
                "variances": var,
                "time": row["time"],
                "inputs": row["inputs"],
                "observed": row["targets"],
                "predictions": forecasts,
            }

        path = dest / "curves" / role / f"{k}.json"
        if path.exists():
            curve = sealed_read(path)
            if curve["identity"] != inputs:
                raise ValueError("Curve decision or event changed")
        else:
            curve = sealed_write(path, {"identity": inputs, **make()})
        curves[k] = curve["artifact_sha256"]
        for name in events:
            events[name][k] = score_row(
                row,
                curve["predictions"][name],
                var,
                models["parent"]["parent"]["basal_level"],
            )
    return curves, events


def run(dest: Path, archive: Path = seq.DEFAULT / "model.json") -> dict:
    """Freeze every choice before grouped assessment. Full-data refit is descriptive."""
    rows, source = base.load_rows(), sealed_read(archive)
    plan = sealed_write(dest / "plan.json", plan_for(rows, source))
    digest = plan["artifact_sha256"]
    splits = plan["panels"] | {
        "full": {f"{r}_ids": sorted(rows) for r in ("fit", "selection", "assessment")}
    }
    models, decisions = {}, {}
    for key, panel in splits.items():
        models[key], decisions[key] = fit_panel(dest, key, panel, rows, source, digest)
    lock = sealed_write(
        dest / "choices.json",
        {
            "plan": digest,
            "decisions": {k: d["artifact_sha256"] for k, d in decisions.items()},
        },
    )
    by_role, curves = {}, {}
    for role, keys in (("assessment", plan["panels"]), ("full", ["full"])):
        curves[role] = {}
        combined = {n: {} for n in (*CANDIDATES, "selected")}
        for key in keys:
            hashes, events = assess_panel(
                dest, role, key, rows, models[key], decisions[key]
            )
            if set(hashes) & set(curves[role]):
                raise ValueError("Repeated assessment event")
            curves[role].update(hashes)
            for n in combined:
                combined[n].update(events[n])
        if set(curves[role]) != set(rows):
            raise ValueError("Expected all training events exactly once")
        by_role[role] = {
            n: {"metrics": aggregate(e), "events": e} for n, e in combined.items()
        }
    selected = decisions["full"]["selected"]
    model = sealed_write(
        dest / "model.json",
        {
            "plan": digest,
            "decisions": lock["artifact_sha256"],
            "family": selected,
            "endpoint": models["full"][selected],
        },
    )
    return sealed_write(
        dest / "summary.json",
        {
            "protocol": plan["protocol"],
            "plan": digest,
            "decisions": lock["artifact_sha256"],
            "folds": decisions,
            "curves": curves,
            "model": model["artifact_sha256"],
            **by_role,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output)
    print(
        json.dumps(
            {
                k: {n: v["metrics"]["nmse"] for n, v in result[k].items()}
                for k in ("assessment", "full")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
