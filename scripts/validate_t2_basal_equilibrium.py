"""Forecast the four official T2 validation events with a frozen parent/basal pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_meal_forecast_metrics as meal_metrics
from scripts import validate_t2_meal_revision_candidate as prior
from scripts.run_t2_meal_revision_policy import _hash

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-basal-equilibrium-20261130"
ARMS = ("parent", "basal")
EVENTS = list(prior.EVENTS)
METRICS = (
    "nmse",
    "peak_time_mae_min",
    "rise_mae",
    "late_change_mae",
    "end_level_mae",
    "fasting_mae",
    "premeal_mae",
    "premeal_onset_mae",
    "control_rmse",
    "control_final_mae",
)


def design(directory: Path) -> dict:
    """Register losses, coverage and eligibility before either model exists."""
    return sealed_write(
        directory / "design.json",
        {
            "protocol": "paired-t2-basal-equilibrium-terminal-validation-1",
            "events": EVENTS,
            "arms": list(ARMS),
            "packet_sha256": prior.VALIDATION,
            "selection": "none; both full-training exports receive all four forecasts",
            "order": "register, lock models, seal all eight forecasts, then score",
            "metrics": list(METRICS),
            "whole_nmse": "matched full-training target variance",
            "fasting": "exclude t0; include samples through first meal/infusion onset",
            "premeal": "first intervention is a meal with onset after t0",
            "control": "zero inputs; post-initial RMSE, final error and nadir",
            "comparison": "mean by event on common qualified rows; separate coverage",
            "percent_error_reduction": "100*(parent-basal)/parent for parent > 0",
            "benchmark_test_accessed": False,
        },
    )


def prepare(root: Path, engine) -> tuple[dict, dict]:
    """Approve only the exported model pair and bind the forecasting code."""
    dest = root / "official-validation"
    study = design(dest)
    manifest = sealed_read(root / "deployment/manifest.json")
    models = {
        arm: sealed_read(root / "deployment" / arm / "model.json") for arm in ARMS
    }
    digests = {a: m["artifact_sha256"] for a, m in models.items()}
    if digests != manifest["models"]:
        raise ValueError("Different model pair from the full-training manifest")
    training_plan = sealed_read(root / "plan.json")
    engine_sha = _hash(Path(engine.__file__))
    for arm, model in models.items():
        if (
            manifest["plan_sha256"] != training_plan["artifact_sha256"]
            or model["plan_sha256"] != manifest["plan_sha256"]
            or model["constructor_sha256"] != engine_sha
            or model["endpoint"]["family"] != training_plan["config"]["arms"][arm]
        ):
            raise ValueError("Exported model identity differs from its training plan")
    for module in (prior.fits, meal_metrics):
        path = Path(module.__file__)
        if training_plan["code"][path.name] != _hash(path):
            raise ValueError("Underlying equation or metric implementation changed")
    endpoints = {a: m["endpoint"] for a, m in models.items()}
    expected_ids = [f"train_{i:03d}" for i in range(16)]
    for arm, endpoint in endpoints.items():
        if sorted(endpoint["fit_ids"]) != expected_ids or not endpoint["qualified"]:
            raise ValueError(f"{arm} must qualify on sixteen registered fitting events")
    if endpoints["parent"]["scales"] != endpoints["basal"]["scales"]:
        raise ValueError("Paired forecast normalization differs")
    files = (
        Path(__file__),
        Path(engine.__file__),
        Path(prior.__file__),
        Path(prior.fits.__file__),
        Path(meal_metrics.__file__),
    )
    plan = sealed_write(
        dest / "plan.json",
        {
            "design_sha256": study["artifact_sha256"],
            "models": digests,
            "events": EVENTS,
            "manifest_sha256": manifest["artifact_sha256"],
            "code": {p.name: _hash(p) for p in files},
        },
    )
    return plan, endpoints


def forecast_pair(dest, plan, endpoints, rows, predictor) -> dict:
    """Both arm locks must exist before a held-out error can be computed."""
    locks = {}
    for arm in ARMS:
        path = dest / arm
        arm_plan = sealed_write(
            path / "plan.json",
            {
                "paired_plan_sha256": plan["artifact_sha256"],
                "model_sha256": plan["models"][arm],
                "events": plan["events"],
            },
        )
        lock = prior.predict_all(path, arm_plan, endpoints[arm], rows, predictor)
        locks[arm] = lock["artifact_sha256"]
    return sealed_write(
        dest / "forecast-lock.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "arms": locks,
        },
    )


def fasting(time, meal, infusion, obs, pred) -> dict:
    """Describe quiet windows, the delayed meal boundary and absolute control levels."""
    t = np.asarray(time, dtype=float)
    y, p = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    meal, infusion = np.asarray(meal), np.asarray(infusion)
    active = np.flatnonzero((meal > 0) | (infusion > 0))
    quiet = not len(active)
    end = len(t) - 1 if quiet else max(0, int(active[0]) - 1)
    delayed_meal = bool(end and not quiet and meal[active[0]] > 0)
    errors = p[1 : end + 1] - y[1 : end + 1]
    before = float(np.mean(abs(errors))) if len(errors) else None
    return {
        "fasting_samples": len(errors),
        "fasting_mae": before,
        "no_intervention": quiet,
        "delayed_meal": delayed_meal,
        "premeal_onset_error": float(p[end] - y[end]) if delayed_meal else None,
        "control_rmse": float(np.sqrt(np.mean(errors**2))) if quiet else None,
        "final_insulin_predicted": float(p[-1]),
        "final_insulin_observed": float(y[-1]),
        "nadir_insulin_predicted": float(min(p)),
        "nadir_insulin_observed": float(min(y)),
    }


def summarize(events: dict) -> dict:
    """Sum over physical events with the same eligibility rules for both models."""
    if not events:
        return {}
    summary = meal_metrics.summarize_events(events)
    values = list(events.values())
    controls = [r for r in values if r["no_intervention"]]
    meals = [r for r in values if r["delayed_meal"]]
    fasting_values = [r["fasting_mae"] for r in values if r["fasting_samples"]]

    def mean(items):
        return float(np.mean(items)) if items else None

    return summary | {
        "fasting_events": len(fasting_values),
        "fasting_mae": mean(fasting_values),
        "premeal_events": len(meals),
        "premeal_mae": mean([r["fasting_mae"] for r in meals]),
        "premeal_onset_mae": mean([abs(r["premeal_onset_error"]) for r in meals]),
        "control_events": len(controls),
        "control_rmse": mean([r["control_rmse"] for r in controls]),
        "control_final_mae": mean(
            [
                abs(r["final_insulin_predicted"] - r["final_insulin_observed"])
                for r in controls
            ]
        ),
    }


def score_pair(dest: Path, plan: dict, endpoints: dict, rows: dict) -> dict:
    """Compare common events after verifying both arms' complete forecast locks."""
    lock = sealed_read(dest / "forecast-lock.json")
    if lock["plan_sha256"] != plan["artifact_sha256"] or set(lock["arms"]) != set(ARMS):
        raise ValueError("Missing or foreign paired forecast lock")
    plans = {}
    for arm in ARMS:
        plans[arm] = sealed_read(dest / arm / "plan.json")
        if (
            plans[arm]["paired_plan_sha256"] != plan["artifact_sha256"]
            or plans[arm]["model_sha256"] != plan["models"][arm]
        ):
            raise ValueError("Foreign arm model identity")
        local = sealed_read(dest / arm / "forecast-lock.json")
        if (
            local["artifact_sha256"] != lock["arms"][arm]
            or set(local["receipts"]) != set(plan["events"])
            or local["plan_sha256"] != plans[arm]["artifact_sha256"]
        ):
            raise ValueError("Missing or foreign arm forecast lock")
    arms = {}
    schedules = {}
    for arm in ARMS:
        path = dest / arm
        evaluated = prior.score(path, plans[arm], endpoints[arm], rows)
        events = {}
        for key, event in evaluated["events"].items():
            curve = sealed_read(path / "forecasts" / f"{key}.json")
            extra = fasting(
                curve["time"],
                curve["meal_rate"],
                curve["infusion_rate"],
                rows[key]["targets"]["I"],
                curve["predicted"]["I"],
            )
            events[key] = event | extra
        arms[arm] = {
            k: evaluated[k]
            for k in ("qualified", "attempted", "failures", "score_receipts")
        }
        arms[arm].update(events=events, metrics=summarize(events))
        if schedules and schedules != evaluated["schedules"]:
            raise ValueError("Paired input schedules differ")
        schedules = evaluated["schedules"]
    common = sorted(set(arms["parent"]["events"]) & set(arms["basal"]["events"]))
    paired_metrics = {
        a: summarize({k: arms[a]["events"][k] for k in common}) for a in ARMS
    }
    paired = {}
    for key in METRICS:
        p, b = (paired_metrics[a].get(key) for a in ARMS)
        if p is not None and b is not None:
            paired[key] = {
                "parent": p,
                "basal": b,
                "basal_minus_parent": b - p,
                "percent_reduction": 100 * (p - b) / p if p > 0 else None,
            }
    return sealed_write(
        dest / "summary.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "forecast_lock": lock["artifact_sha256"],
            "models": plan["models"],
            "arms": arms,
            "common_events": common,
            "paired": paired,
            "schedules": schedules,
            "fit_requests": 0,
            "benchmark_test_accessed": False,
            "official_validation": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("design", "prepare", "forecast", "score", "run"),
        nargs="?",
        default="run",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    dest = args.root / "official-validation"
    with _lock(dest):
        if args.stage == "design":
            print(design(dest)["artifact_sha256"])
            return
        from scripts import t2_basal_equilibrium_fits as engine

        plan, endpoints = prepare(args.root, engine)
        if args.stage == "prepare":
            print(plan["artifact_sha256"])
            return
        rows = prior.load_validation()
        if args.stage in ("forecast", "run"):
            forecast_pair(dest, plan, endpoints, rows, engine.predict)
        if args.stage in ("score", "run"):
            result = score_pair(dest, plan, endpoints, rows)
            print(json.dumps(result["paired"], indent=2))


if __name__ == "__main__":
    main()
