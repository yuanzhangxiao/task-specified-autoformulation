"""Reporting-only checks on measured and forecast T2 meal responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from scripts import t2_meal_forecast_metrics as metrics

TIMING_MIN = 10.0
ABSOLUTE_INSULIN = 5.0
RISE_FRACTION = 0.10
PROMINENCE = 10.0
TARGETS = metrics.TARGETS
ARMS = ("parent", "selected")
CHECKS = {
    "timing": "Peak timing",
    "rise": "Peak rise",
    "late_change": "Final-hour change",
    "endpoint": "Final level",
    "split_peaks": "Split-meal peaks",
}


def peaks(time: np.ndarray, insulin: np.ndarray, onset: float) -> list[float]:
    """Return interior local peaks with prominence ≥10 pmol/L after first meal."""
    start = int(np.searchsorted(time, onset))
    indices, _ = find_peaks(insulin[start:], prominence=PROMINENCE)
    return time[indices + start].tolist()


def shape_event(
    time: list,
    meal_rate: list,
    observed: Mapping[str, list],
    predicted: Mapping[str, list],
    variances: Mapping[str, float],
) -> dict[str, Any]:
    """Score the main peak, late response and secondary maxima on one event."""
    event = metrics.event_metrics(time, meal_rate, observed, predicted, variances)
    t = np.asarray(time, dtype=float)
    actual = np.asarray(observed["I"], dtype=float)
    forecast = np.asarray(predicted["I"], dtype=float)
    event["insulin_rmse"] = float(np.sqrt(np.mean((forecast[1:] - actual[1:]) ** 2)))
    checks: dict[str, bool] = {}
    event["checks"] = checks
    if not event["meal_count"]:
        event["no_meal_max_insulin_error"] = float(np.max(np.abs(forecast - actual)))
        return event
    checks["timing"] = abs(event["peak_time_error_min"]) <= TIMING_MIN
    rise_tolerance = max(
        ABSOLUTE_INSULIN, RISE_FRACTION * abs(event["observed"]["rise"])
    )
    checks["rise"] = abs(event["rise_error"]) <= rise_tolerance
    checks["endpoint"] = abs(event["end_level_error"]) <= ABSOLUTE_INSULIN
    if event["late_change_error"] is not None:
        checks["late_change"] = abs(event["late_change_error"]) <= ABSOLUTE_INSULIN
    observed_peaks = peaks(t, actual, event["onset_min"])
    predicted_peaks = peaks(t, forecast, event["onset_min"])
    event["peak_level_error"] = (
        event["predicted"]["peak_level"] - event["observed"]["peak_level"]
    )
    event["late_targets"] = {}
    for name in TARGETS:
        error = np.subtract(predicted[name], observed[name])
        late_change = None
        if event["late_change_error"] is not None:
            late_change = float(error[-1] - np.interp(t[-1] - 60, t, error))
        event["late_targets"][name] = {
            "end_error": float(error[-1]),
            "late_change_error": late_change,
        }
    event["prominent_peaks"] = {"observed": observed_peaks, "forecast": predicted_peaks}
    if event["meal_count"] > 1:
        checks["split_peaks"] = len(observed_peaks) == len(predicted_peaks) and all(
            abs(a - b) <= TIMING_MIN
            for a, b in zip(observed_peaks, predicted_peaks, strict=True)
        )
    return event


def shape_summary(events: dict[str, dict]) -> dict:
    """Pool event metrics with explicit denominators for each applicable check."""
    checks = {}
    for key in CHECKS:
        applicable = [i for i, e in events.items() if key in e["checks"]]
        checks[key] = {
            "matched": sum(events[i]["checks"][key] for i in applicable),
            "applicable": len(applicable),
            "failed_ids": [i for i in applicable if not events[i]["checks"][key]],
        }
    meal_ids = [i for i, e in events.items() if e["meal_count"]]
    passed = [i for i in meal_ids if all(events[i]["checks"].values())]
    late = {}
    for name in TARGETS:
        late[name] = {}
        for error in ("end_error", "late_change_error"):
            values = [events[i]["late_targets"][name][error] for i in meal_ids]
            valid = [abs(v) for v in values if v is not None]
            late[name][error] = float(np.mean(valid)) if valid else None
    return metrics.summarize_events(events) | {
        "checks": checks,
        "late_target_mae": late,
        "peak_level_mae": (
            float(np.mean([abs(events[i]["peak_level_error"]) for i in meal_ids]))
            if meal_ids
            else None
        ),
        "all_meal_checks_matched": passed,
        "all_meal_checks_failed_ids": [i for i in meal_ids if i not in passed],
    }


def infusion_contrast(
    meal_only: dict, meal_infusion: dict, meal_name: str, infusion_name: str
) -> dict:
    """Contrast equal meals at common times under a shared fitted model."""
    a, b = meal_only, meal_infusion
    if (
        a["fold"] != b["fold"]
        or not np.array_equal(a["time"], b["time"])
        or not np.array_equal(a["inputs"][meal_name], b["inputs"][meal_name])
        or np.any(a["inputs"][infusion_name])
        or not np.any(b["inputs"][infusion_name])
        or any(a["observed"][k][0] != b["observed"][k][0] for k in TARGETS)
    ):
        raise ValueError(
            "Infusion contrast requires matched initial targets, meal and fold"
        )
    t = np.asarray(a["time"], dtype=float)
    first_positive = np.flatnonzero(np.asarray(b["inputs"][infusion_name]) > 0)[0]
    start = max(0, int(first_positive) - 1)
    measured = np.asarray(b["observed"]["I"]) - np.asarray(a["observed"]["I"])
    index = start + int(np.argmax(measured[start:]))
    result: dict[str, Any] = {
        "observed_max_increase": float(measured[index]),
        "time_at_max_increase_min": float(t[index]),
        "infusion_onset_min": float(t[start]),
    }
    for arm in ARMS:
        predicted = np.asarray(b["predictions"][arm]["I"]) - np.asarray(
            a["predictions"][arm]["I"]
        )
        result[arm] = {
            "at_measured_max": float(predicted[index]),
            "rmse_after_onset": float(
                np.sqrt(np.mean((predicted[start:] - measured[start:]) ** 2))
            ),
        }
    return result
