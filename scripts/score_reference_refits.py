"""Replay and score every frozen fit. These controls never select a forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fitted_direction_audit import load_direction_rules
from autoformalism.research.freeze_contract import audit_structure
from autoformalism.research.pathway_public_contract import load_pathway_contract
from autoformalism.research.staged_fitted_direction import audit_staged_directions
from autoformalism.staged_topology import content_hash
from scripts import run_reference_refits as run
from scripts.audit_staged_directions import meal_effects
from scripts.reference_equations import BASIN, T2, meal
from scripts.t2_meal_forecast_metrics import event_metrics, summarize_events


def errors(curves: list[dict], scales: dict) -> dict:
    """Use population training SD, equal event and target weights, omit t0."""
    by_event = {}
    for record in curves:
        mse = {}
        for name in scales:
            diff = np.subtract(record["predicted"][name], record["observed"][name])
            mse[name] = float(np.mean(diff[1:] ** 2))
        by_event[record["trajectory_id"]] = mse
    if not curves or len(by_event) != len(curves) or not scales:
        raise ValueError("Require distinct scored events")
    mean = {n: float(np.mean([e[n] for e in by_event.values()])) for n in scales}
    return {
        "nmse": float(np.mean([mean[n] / scales[n] ** 2 for n in mean])),
        "rmse": {n: m**0.5 for n, m in mean.items()},
        "event_mse": by_event,
    }


def dips(curves: list[dict], level: float, split: str) -> dict:
    """Count an event as a dip if insulin falls >1 below both baseline and I(0)."""

    def ids(key):
        return {
            c["trajectory_id"]
            for c in curves
            if min(level, c["observed"]["I"][0]) - min(c[key]["I"]) > 1
        }

    observed, predicted = ids("observed"), ids("predicted")
    return {
        f"{split}_dips_observed": len(observed),
        f"{split}_dips_captured": len(observed & predicted),
        f"{split}_false_dips": len(predicted - observed),
    }


def _t2(spec, fit, train, validation, training_curves, curves):
    contract = load_pathway_contract(
        run.PUBLIC / T2, "phase_b_dalla_man_t2_canonical_named_easy"
    )
    rules = load_direction_rules(contract)
    graph = spec["graph"]
    paths = audit_structure(
        contract,
        {
            "rhs_sources": fit["effective_sources"],
            "latent_states": ["M", "A"],
            "target_kinds": {t: graph["variable_types"][t] for t in fit["scales"]},
        },
    )
    directions = audit_staged_directions(
        graph,
        spec["formula"],
        fit,
        train,
        rules,
        [{"requirement_id": "delayed_insulin_action", "memory_states": ["A"]}],
    )
    entry = spec | {"fit": fit | {"constrained_targets": sorted(fit["scales"])}}
    effects = meal_effects(
        entry,
        train,
        training_curves,
        next(r for r in rules if r["id"] == "meal_pathway"),
    )
    basal = spec["calibration"]["resting_insulin"]["basal_level"]
    rates = {r["trajectory_id"]: r["inputs"][meal.MEAL] for r in validation}
    variances = {k: v * v for k, v in fit["scales"].items()}
    metrics = summarize_events(
        [
            event_metrics(
                c["time"],
                rates[c["trajectory_id"]],
                c["observed"],
                c["predicted"],
                variances,
            )
            for c in curves
        ]
    )
    return (
        dips(training_curves, basal, "training")
        | dips(curves, basal, "validation")
        | {
            "suppression_gain": fit["parameters"].get("k", 0.0) ** 2,
            "peak_mae_minutes": metrics["peak_time_mae_min"],
            "validation_meals": metrics,
            "public_paths": paths,
            "local_direction_status": directions["status"],
            "directions": directions,
            "training_meal_effects": effects,
        }
    )


def replay(spec, fit, rows, split):
    """Recheck the two numerical grids and sample hidden-state extrema as well."""
    parsed = solver._rows(rows, split)
    names = sorted(fit["scales"])
    if split == "train":
        report = solver._check_grid(
            spec["graph"],
            spec["formula"],
            parsed,
            fit["parameters"],
            names,
            np.array([fit["scales"][t] for t in names]),
            curves=True,
        )
        if report["status"] != "scored" or not np.isclose(
            report["pooled_nmse"], fit["training_nmse"], rtol=1e-9, atol=1e-12
        ):
            raise ValueError("Training forecast failed to reproduce")
    elif split == "val":
        report = solver.score_formula(spec["graph"], spec["formula"], fit, rows)
    else:
        raise ValueError("Unknown partition")
    if report["status"] != "scored":
        return report
    if "balance" in spec:
        model = solver._Rollout(spec["graph"], spec["formula"], names, 4)
        values = model.run(
            [model.record(r) for r in parsed],
            [fit["parameters"][k] for k in model.parameters],
        )
        report["upstream_minimum"] = min(
            float(x[model.states.index("h_up")].min()) for _, x in values
        )
        if (
            min(fit["parameters"].values()) <= 0
            or report["upstream_minimum"] < -1.0e-10
            or report["maximum_storage_gain_above_inflow_m3"] > 1.0e-8
        ):
            report["status"] = "invalid_basin"
    if any(report["negative_samples"].values()):
        report["status"] = "negative_target"
    return report


def score(root: Path) -> dict:
    """Check the closed training roster before opening even one validation file."""
    with _lock(root):
        frozen, plan, train = run.frozen_inputs(root)
        val = {k: run.events(k, "val") for k in train}
        results = []
        for path, _, model, arm, spec, rows, _ in run._jobs(root, plan, train):
            record = sealed_read(path)
            if frozen["fits"][path.name] != record["artifact_sha256"]:
                raise ValueError("Changed fit receipt")
            fit = record["fit"]
            task = plan["tasks"][model]
            row = {
                "model": model,
                "arm": arm,
                "status": fit["status"],
                "parameters": len(spec["formula"]["parameters"]),
                "evaluations": fit["evaluations"],
                "training_nmse": None,
                "validation_nmse": None,
                "features": {},
                "curves": [],
                "reference_nmse": plan["scoring"]["diagnostic_references"][model],
            }
            results.append(row)
            if fit["status"] != "fitted":
                continue
            training = replay(spec, fit, rows, "train")
            if training["status"] != "scored":
                row["status"] = training["status"]
                continue
            row["training_nmse"] = errors(training["curves"], fit["scales"])["nmse"]
            validation = replay(spec, fit, val[task], "val")
            row["status"] = validation["status"]
            if validation["status"] != "scored":
                continue
            row["curves"] = curves = validation["curves"]
            measures = errors(curves, fit["scales"])
            row["validation_nmse"] = measures.pop("nmse")
            row["features"] = measures | {
                "minimum": validation["minimum_prediction"],
                "grid_gap": validation["maximum_scaled_grid_difference"],
            }
            if task == T2:
                row["features"].update(
                    _t2(spec, fit, rows, val[task], training["curves"], curves)
                )
            if task == BASIN:
                row["features"].update(
                    {
                        k: validation[k]
                        for k in (
                            "maximum_storage_gain_above_inflow_m3",
                            "upstream_minimum",
                        )
                    }
                )
        return sealed_write(
            root / "summary.json",
            {
                "frozen": frozen["artifact_sha256"],
                "validation": {k: content_hash(v) for k, v in val.items()},
                "scoring": plan["scoring"],
                "rows": results,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.ROOT)
    for row in score(parser.parse_args().root)["rows"]:
        print(
            row["model"],
            row["arm"],
            row["status"],
            row["training_nmse"],
            row["validation_nmse"],
        )
