"""Compare two frozen T2 insulin equations on all four public validation events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_basal_equilibrium_fits as basal_fits
from scripts import validate_t2_basal_equilibrium as basal
from scripts import validate_t2_meal_revision_candidate as original
from scripts.run_t2_meal_revision_policy import _hash

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-insulin-undershoot-20261130"
FAMILIES = {"parent": "basal", "revised": "glucose_suppression"}
THRESHOLD = 1.0
METRICS = (*basal.METRICS, "undershoot_depth_mae", "observed_nadir_mae")


def design(dest: Path) -> dict:
    """Record the comparison without loading the validation packet or either fit."""
    return sealed_write(
        dest / "design.json",
        {
            "protocol": "paired-t2-insulin-undershoot-validation-1",
            "events": list(original.EVENTS),
            "families": FAMILIES,
            "packet_sha256": original.VALIDATION,
            "metrics": list(METRICS),
            "evaluation": (
                "Freeze both all-training exports; seal all "
                "eight forecasts before scoring."
            ),
            "reference": (
                "min(observed I(0), shared training-calibrated basal insulin B)"
            ),
            "depth": "max(0, reference minus minimum insulin strictly after t0)",
            "nadir": (
                "First post-initial grid point attaining "
                "the minimum within the whole event."
            ),
            "observed_nadir_mae": (
                "Absolute insulin error at the observed "
                "post-initial nadir, averaged over events."
            ),
            "threshold_pmol_per_L": THRESHOLD,
            "capture": (
                "Observed and predicted depths both exceed "
                "the threshold; timing is scored separately."
            ),
            "comparison": (
                "Equal event weights on common qualified "
                "forecasts; failures counted by arm."
            ),
            "selection_or_fitting": False,
            "benchmark_test_accessed": False,
        },
    )


def undershoot(time, observed, predicted, level: float) -> dict:
    """Measure the two post-initial nadirs and compare predictions at the same time."""
    time, obs, pred = (np.asarray(a, dtype=float) for a in (time, observed, predicted))
    if (
        time.ndim != 1
        or len(time) < 2
        or obs.shape != time.shape
        or pred.shape != time.shape
        or not np.isfinite([time, obs, pred]).all()
        or np.any(np.diff(time) <= 0)
        or not np.isfinite(level)
        or level < 0
    ):
        raise ValueError(
            "Require finite aligned time series and a nonnegative basal level"
        )
    reference = min(level, float(obs[0]))
    oi, pi = (1 + int(np.argmin(curve[1:])) for curve in (obs, pred))
    do, dp = (max(0.0, reference - float(value)) for value in (obs[oi], pred[pi]))
    return {
        "reference": reference,
        "observed_nadir": float(obs[oi]),
        "observed_nadir_time_min": float(time[oi]),
        "predicted_nadir": float(pred[pi]),
        "predicted_nadir_time_min": float(time[pi]),
        "predicted_at_observed_nadir": float(pred[oi]),
        "error_at_observed_nadir": float(pred[oi] - obs[oi]),
        "observed_depth": do,
        "predicted_depth": dp,
        "captured": do > THRESHOLD and dp > THRESHOLD,
        "false_positive": do <= THRESHOLD and dp > THRESHOLD,
    }


def prepare(root: Path, engine) -> tuple[dict, dict]:
    """Bind the two deployable models to the training plan, choices and fitter."""
    dest = root / "official-validation"
    study = design(dest)
    training = sealed_read(root / "plan.json")
    choices = sealed_read(root / "choices.json")
    manifest = sealed_read(root / "deployment/manifest.json")
    ids = [f"train_{i:03d}" for i in range(16)]
    if (
        training["config"]["arms"] != FAMILIES
        or choices["plan_sha256"] != training["artifact_sha256"]
        or manifest["plan_sha256"] != training["artifact_sha256"]
        or manifest["choices_sha256"] != choices["artifact_sha256"]
        or sorted(manifest["fit_ids"]) != ids
        or set(manifest["models"]) != set(FAMILIES)
    ):
        raise ValueError("Unmatched training plan, locked choices or model manifest")
    train_code = (engine, original.fits, basal_fits, original.metrics)
    for module in train_code:
        path = Path(module.__file__)
        if training["code"].get(path.name) != _hash(path):
            raise ValueError("Fitted equation or scoring code changed after training")
    endpoints = {}
    for arm, family in FAMILIES.items():
        model = sealed_read(root / "deployment" / arm / "model.json")
        endpoint = model["endpoint"]
        if (
            model["artifact_sha256"] != manifest["models"][arm]
            or model["constructor_sha256"]
            != training["code"][Path(engine.__file__).name]
            or model["plan_sha256"] != training["artifact_sha256"]
            or endpoint["family"] != family
            or not endpoint["qualified"]
            or sorted(endpoint["fit_ids"]) != ids
        ):
            raise ValueError(f"Different {arm} model or fitting cohort")
        endpoints[arm] = endpoint
    for key in ("scales", "basal_level"):
        if endpoints["parent"][key] != endpoints["revised"][key]:
            raise ValueError(
                "Mismatched training scale or basal reference between models"
            )
    files = [Path(v.__file__) for v in (original, basal, *train_code)] + [
        Path(__file__)
    ]
    plan = sealed_write(
        dest / "plan.json",
        {
            "design_sha256": study["artifact_sha256"],
            "manifest_sha256": manifest["artifact_sha256"],
            "choices_sha256": choices["artifact_sha256"],
            "models": manifest["models"],
            "events": study["events"],
            "code": {path.name: _hash(path) for path in files},
        },
    )
    return plan, endpoints


def forecast_pair(
    dest: Path, plan: dict, endpoints: dict, rows: dict, predictor
) -> dict:
    """Generate receipts for both complete sets of forecasts before comparing."""
    locks = {}
    for arm in FAMILIES:
        folder = dest / arm
        arm_plan = sealed_write(
            folder / "plan.json",
            {
                "paired_plan_sha256": plan["artifact_sha256"],
                "model_sha256": plan["models"][arm],
                "events": plan["events"],
            },
        )
        lock = original.predict_all(folder, arm_plan, endpoints[arm], rows, predictor)
        locks[arm] = lock["artifact_sha256"]
    return sealed_write(
        dest / "forecast-lock.json",
        {"plan_sha256": plan["artifact_sha256"], "arms": locks},
    )


def _verify_pair(dest: Path, plan: dict) -> tuple[dict, dict]:
    """Check both complete receipt sets before evaluating even the first model."""
    lock = sealed_read(dest / "forecast-lock.json")
    if lock["plan_sha256"] != plan["artifact_sha256"] or set(lock["arms"]) != set(
        FAMILIES
    ):
        raise ValueError("Foreign paired forecast lock")
    plans = {}
    for arm in FAMILIES:
        ap = plans[arm] = sealed_read(dest / arm / "plan.json")
        local = sealed_read(dest / arm / "forecast-lock.json")
        if (
            ap["paired_plan_sha256"] != plan["artifact_sha256"]
            or ap["model_sha256"] != plan["models"][arm]
            or ap["events"] != plan["events"]
            or local["plan_sha256"] != ap["artifact_sha256"]
            or local["artifact_sha256"] != lock["arms"][arm]
            or set(local["receipts"]) != set(ap["events"])
        ):
            raise ValueError("Missing or foreign arm forecast lock")
        for event, digest in local["receipts"].items():
            curve = sealed_read(dest / arm / "forecasts" / f"{event}.json")
            if (
                curve["artifact_sha256"] != digest
                or curve["plan_sha256"] != ap["artifact_sha256"]
                or curve["id"] != event
            ):
                raise ValueError("Forecast differs from the paired lock")
    return lock, plans


def summarize(events: dict) -> dict:
    """Average eligible events and give explicit denominators for detection."""
    summary = basal.summarize(events)
    dips = [e["undershoot"] for e in events.values()]
    if dips:
        return summary | {
            "undershoot_depth_mae": float(
                np.mean([abs(d["predicted_depth"] - d["observed_depth"]) for d in dips])
            ),
            "observed_nadir_mae": float(
                np.mean([abs(d["error_at_observed_nadir"]) for d in dips])
            ),
            "undershoot_events": sum(d["observed_depth"] > THRESHOLD for d in dips),
            "undershoots_captured": sum(d["captured"] for d in dips),
            "undershoot_false_positives": sum(d["false_positive"] for d in dips),
        }
    return summary


def score_pair(dest: Path, plan: dict, endpoints: dict, rows: dict) -> dict:
    """Score the complete pair, retaining failed events and all common event IDs."""
    lock, plans = _verify_pair(dest, plan)
    arms = {}
    schedules = {}
    for arm in FAMILIES:
        folder = dest / arm
        result = original.score(folder, plans[arm], endpoints[arm], rows)
        if schedules and schedules != result["schedules"]:
            raise ValueError("Mismatched validation input schedules")
        schedules = result["schedules"]
        events = {}
        for key, event in result["events"].items():
            forecast = sealed_read(folder / "forecasts" / f"{key}.json")
            t, pred = forecast["time"], forecast["predicted"]["I"]
            obs = rows[key]["targets"]["I"]
            fasting = basal.fasting(
                t, forecast["meal_rate"], forecast["infusion_rate"], obs, pred
            )
            events[key] = (
                event
                | fasting
                | {
                    "undershoot": undershoot(
                        t, obs, pred, endpoints[arm]["basal_level"]
                    )
                }
            )
        arms[arm] = {
            k: result[k]
            for k in ("qualified", "attempted", "failures", "score_receipts")
        }
        arms[arm].update(events=events, metrics=summarize(events))
    common = sorted(set(arms["parent"]["events"]) & set(arms["revised"]["events"]))
    paired_metrics = {
        arm: summarize({k: arms[arm]["events"][k] for k in common}) for arm in FAMILIES
    }
    paired = {}
    for key in METRICS:
        p, r = (paired_metrics[arm].get(key) for arm in FAMILIES)
        if p is not None and r is not None:
            paired[key] = {"parent": p, "revised": r, "revised_minus_parent": r - p}
    return sealed_write(
        dest / "summary.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "forecast_lock": lock["artifact_sha256"],
            "models": plan["models"],
            "arms": arms,
            "common_events": common,
            "paired": paired,
            "paired_metrics": paired_metrics,
            "schedules": schedules,
            "fit_requests": 0,
            "benchmark_test_accessed": False,
            "official_validation": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("design", "prepare", "forecast", "score", "run"),
        default="run",
        nargs="?",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    dest = args.root / "official-validation"
    with _lock(dest):
        if args.stage == "design":
            print(design(dest)["artifact_sha256"])
            return
        from scripts import t2_insulin_undershoot_fits as engine

        plan, endpoints = prepare(args.root, engine)
        if args.stage == "prepare":
            print(plan["artifact_sha256"])
            return
        rows = original.load_validation()
        if args.stage in ("forecast", "run"):
            forecast_pair(dest, plan, endpoints, rows, engine.predict)
        if args.stage in ("score", "run"):
            print(
                json.dumps(score_pair(dest, plan, endpoints, rows)["paired"], indent=2)
            )


if __name__ == "__main__":
    main()
