"""Score the frozen all-training T2 model once on all four public validation events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_revision_policy as experiment
from scripts import t2_meal_forecast_metrics as metrics
from scripts import t2_meal_revision_fits as fits
from scripts.matched_equation_experiment import TRAIN_FILE, _registered
from scripts.trajectory_functions import VALIDATION

MODEL = "ab9d0c733322dd4138788568a56f0cfedcef672b30979350dc918131222920db"
EVENTS = tuple(f"val_{i:03d}" for i in range(4))


def prepare(root: Path) -> dict:
    """Lock model, events and scoring rules before reading validation."""
    model = sealed_read(root / "deployment/model.json")
    if model["artifact_sha256"] != MODEL:
        raise ValueError("Different frozen candidate")
    if model["constructor_sha256"] != experiment._hash(Path(fits.__file__)):
        raise ValueError("Forecast implementation changed")
    return sealed_write(
        root / "deployment-validation/plan.json",
        {
            "protocol": "t2-frozen-meal-model-validation-1",
            "model_sha256": MODEL,
            "validation_sha256": VALIDATION,
            "events": list(EVENTS),
            "source_sha256": experiment._hash(Path(__file__)),
            "metrics_sha256": experiment._hash(Path(metrics.__file__)),
            "qualification": "finite outputs at least -1e-8 on the recorded grid",
            "normalization": "all-training variance for each target",
            "failure_handling": "record failed events and coverage",
            "ordering": "freeze model, seal four forecasts, then score",
            "training_or_selection": False,
            "test_accessed": False,
        },
    )


def load_validation() -> dict:
    """Return all rows for the single simulator cell in the pinned validation packet."""
    packet = _registered(TRAIN_FILE.with_name("validation.json"), VALIDATION)
    rows = packet["rows"][fits.T2]
    index = {r["trajectory_id"]: r for r in rows}
    if sorted(index) != list(EVENTS) or len(index) != len(rows):
        raise ValueError("Expected the four registered public validation events")
    return index


def predict_all(destination, plan, endpoint, rows, predictor=fits.predict) -> dict:
    """Seal every deployment forecast while exposing only inputs and initial targets."""
    receipts = {}
    for key in plan["events"]:
        row = rows[key]
        t = np.asarray(row["time"])
        inputs = row["inputs"]
        available = {
            "time": t,
            "trajectory_id": key,
            "inputs": inputs,
            "auxiliaries": row["auxiliaries"],
            "targets": {n: [row["targets"][n][0]] for n in ("Gp", "I")},
        }
        error, values = None, {}
        try:
            curves = predictor(endpoint, available)
            for target in metrics.TARGETS:
                y = np.asarray(curves[target], dtype=float)
                if y.shape != t.shape or not np.all(np.isfinite(y)) or min(y) < -1e-8:
                    raise ValueError(f"Unqualified {target} trajectory")
                values[target] = y.tolist()
        except (ArithmeticError, ValueError) as problem:
            error, values = str(problem), {}
        saved = sealed_write(
            destination / "forecasts" / (key + ".json"),
            {
                "plan_sha256": plan["artifact_sha256"],
                "id": key,
                "time": t.tolist(),
                "meal_rate": list(inputs[fits.MEAL]),
                "infusion_rate": list(inputs[fits.INFUSION]),
                "predicted": values,
                "error": error,
            },
        )
        receipts[key] = saved["artifact_sha256"]
    return sealed_write(
        destination / "forecast-lock.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "receipts": receipts,
        },
    )


def score(destination, plan, endpoint, rows) -> dict:
    """Assess the four frozen forecasts on the registered metrics."""
    lock = sealed_read(destination / "forecast-lock.json")
    if set(lock["receipts"]) != set(plan["events"]) or (
        lock["plan_sha256"] != plan["artifact_sha256"]
    ):
        raise ValueError("Require complete forecasts sealed against this plan")
    accepted, failed, schedules, scores = {}, {}, {}, {}
    variances = {n: float(endpoint["scales"][n]) ** 2 for n in metrics.TARGETS}
    for key in plan["events"]:
        curve = sealed_read(destination / "forecasts" / (key + ".json"))
        if (
            curve["artifact_sha256"] != lock["receipts"][key]
            or curve["plan_sha256"] != plan["artifact_sha256"]
            or curve["id"] != key
        ):
            raise ValueError("Changed forecast receipt")
        schedule = schedules[key] = {
            "meal_g": float(np.trapezoid(curve["meal_rate"], curve["time"])),
            "infusion_pmol_per_kg": float(
                np.trapezoid(curve["infusion_rate"], curve["time"])
            ),
        }
        observed = {n: list(rows[key]["targets"][n]) for n in metrics.TARGETS}
        if curve["error"] is None:
            accepted[key] = metrics.event_metrics(
                curve["time"],
                curve["meal_rate"],
                observed,
                curve["predicted"],
                variances,
            )
        else:
            failed[key] = curve["error"]
        receipt = sealed_write(
            destination / "scores" / (key + ".json"),
            {
                "id": key,
                "forecast_lock": lock["artifact_sha256"],
                "forecast_sha256": curve["artifact_sha256"],
                "observed": observed,
                "metrics": accepted.get(key),
                "error": failed.get(key),
                "schedule": schedule,
            },
        )
        scores[key] = receipt["artifact_sha256"]
    return sealed_write(
        destination / "summary.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "forecast_lock": lock["artifact_sha256"],
            "model_sha256": plan["model_sha256"],
            "score_receipts": scores,
            "events": accepted,
            "schedules": schedules,
            "metrics": metrics.summarize_events(accepted) if accepted else {},
            "qualified": len(accepted),
            "attempted": len(plan["events"]),
            "failures": failed,
            "official_validation": True,
            "benchmark_test_accessed": False,
            "fit_requests": 0,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "forecast", "score", "run"),
        nargs="?",
        default="run",
    )
    parser.add_argument("--root", type=Path, default=experiment.DEFAULT)
    args = parser.parse_args()
    destination = args.root / "deployment-validation"
    with _lock(destination):
        plan = prepare(args.root)
        if args.stage == "prepare":
            print(plan["artifact_sha256"])
            return
        endpoint = sealed_read(args.root / "deployment/model.json")["endpoint"]
        rows = load_validation()
        if args.stage in ("forecast", "run"):
            predict_all(destination, plan, endpoint, rows)
        if args.stage in ("score", "run"):
            result = score(destination, plan, endpoint, rows)
            print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
