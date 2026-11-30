"""Replay an insulin basal term with the old coefficients held fixed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_meal_forecast_metrics as metrics
from scripts import t2_meal_revision_fits as prior

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-basal-equilibrium-20261130"


def floor_witness(time, recorded, basal_level: float) -> dict:
    """Largest proven undershoot of the trajectory-independent lower envelope."""
    t, insulin = np.asarray(time, dtype=float), np.asarray(recorded, dtype=float)
    if (
        not np.isfinite(basal_level)
        or basal_level < 0
        or t.ndim != 1
        or not len(t)
        or t.shape != insulin.shape
        or np.any(np.diff(t) <= 0)
        or not np.all(np.isfinite(t))
        or not np.all(np.isfinite(insulin))
    ):
        raise ValueError("Require a valid basal level and finite, aligned trajectory")
    floor = min(basal_level, float(insulin[0]))
    i = int(np.argmin(insulin))
    return {
        "lower_envelope": floor,
        "observed_min": float(insulin[i]),
        "time_min": float(t[i]),
        "error_lower_bound": max(0.0, floor - float(insulin[i])),
    }


def matched_endpoints(parent: dict, basal: dict) -> dict:
    """Switch on the calibrated basal term in an otherwise identical endpoint."""
    if (parent["family"], basal["family"]) != ("recovery", "basal"):
        raise ValueError("Expected recovery and basal families")
    if any(
        parent[k] != basal[k] for k in ("fit_ids", "normalizers", "scales", "substeps")
    ):
        raise ValueError("Initial calibration or solver differs between endpoints")
    if parent["parameters"].keys() != basal["parameters"].keys():
        raise ValueError("Stimulated families have different parameter coordinates")
    return {
        "parent": parent,
        "basal_fixed": basal | {"parameters": parent["parameters"]},
        "basal_refit": basal,
    }


def audit(root: Path) -> dict:
    """Assess all training events, without fitting or choosing an endpoint."""
    from scripts import t2_basal_equilibrium_fits as engine

    receipts = {
        arm: sealed_read(root / "deployment" / arm / "model.json")
        for arm in ("parent", "basal")
    }
    cases = matched_endpoints(*(receipts[k]["endpoint"] for k in ("parent", "basal")))
    rows = prior.load_rows()
    if set(rows) != set(cases["parent"]["fit_ids"]):
        raise ValueError("Expected the identical full training cohort")
    variances = {k: val**2 for k, val in cases["parent"]["scales"].items()}
    scores = {name: [] for name in cases}
    control_rmse = {name: [] for name in cases}
    witnesses = {}
    insulin_differences = []
    max_delta_gp = 0.0
    for row in rows.values():
        t = row["time"]
        witnesses[row["trajectory_id"]] = floor_witness(
            t, row["targets"]["I"], cases["basal_refit"]["basal_level"]
        )
        meal = row["inputs"][prior.MEAL]
        is_control = not (np.any(meal) or np.any(row["inputs"][prior.INFUSION]))
        available = row | {"targets": {k: [row["targets"][k][0]] for k in ("I", "Gp")}}
        forecast = {
            name: engine.predict(endpoint, available)
            for name, endpoint in cases.items()
        }
        for name, values in forecast.items():
            scores[name].append(
                metrics.event_metrics(t, meal, row["targets"], values, variances)
            )
            if is_control:
                error = values["I"][1:] - np.asarray(row["targets"]["I"])[1:]
                control_rmse[name].append(float(np.sqrt(np.mean(error**2))))
        insulin_differences.append(
            forecast["basal_fixed"]["I"] - forecast["parent"]["I"]
        )
        max_delta_gp = max(
            max_delta_gp,
            float(
                np.max(abs(forecast["basal_fixed"]["Gp"] - forecast["parent"]["Gp"]))
            ),
        )
    return sealed_write(
        root / "fixed-coefficients.json",
        {
            "scope": "in_sample",
            "optimizer_calls": 0,
            "basal_level": cases["basal_refit"]["basal_level"],
            "training_floor_witnesses": witnesses,
            "models": {k: v["artifact_sha256"] for k, v in receipts.items()},
            "metrics": {
                name: metrics.summarize_events(values)
                | {
                    "control_rmse": float(np.mean(control_rmse[name])),
                    "control_events": len(control_rmse[name]),
                }
                for name, values in scores.items()
            },
            "fixed_coefficient_effect": {
                "max_abs_glucose_difference": max_delta_gp,
                "min_insulin_difference": float(
                    min(v.min() for v in insulin_differences)
                ),
                "max_insulin_difference": float(
                    max(v.max() for v in insulin_differences)
                ),
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(audit(parser.parse_args().root)["artifact_sha256"])
