"""Whole-event forecast errors in the public units of the T2 task."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

TARGETS = ("Gp", "I", "U")
LATE_MINUTES = 60.0


def event_metrics(time, meal_rate, observed, predicted, variances) -> dict:
    """Score a forecast; use the dominant peak after the first meal in an event."""
    t = np.asarray(time, dtype=float)
    meal = np.asarray(meal_rate, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected at least two finite, increasing observation times")
    if meal.shape != t.shape or not np.all(np.isfinite(meal)) or np.any(meal < 0):
        raise ValueError("Invalid supplied meal rate")
    truth, forecast, target_nmse = {}, {}, {}
    for name in TARGETS:
        y, p = (
            np.asarray(observed[name], dtype=float),
            np.asarray(predicted[name], dtype=float),
        )
        if y.shape != t.shape or p.shape != t.shape or not np.all(np.isfinite([y, p])):
            raise ValueError(f"Invalid observations or predictions for {name}")
        variance = float(variances[name])
        if not (variance > 0 and np.isfinite(variance)):
            raise ValueError(f"Invalid fitting variance for {name}")
        truth[name], forecast[name] = y, p
        target_nmse[name] = float(np.mean((p[1:] - y[1:]) ** 2) / variance)
    active = meal > 0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    result = {
        "nmse": float(np.mean(list(target_nmse.values()))),
        "target_nmse": target_nmse,
        "meal_count": len(starts),
        "onset_min": None,
        "observed": {},
        "predicted": {},
        **dict.fromkeys(
            (
                "peak_time_error_min",
                "rise_error",
                "late_change_error",
                "end_level_error",
            )
        ),
    }
    if not len(starts):
        return result
    # Supplied piecewise-linear rates first rise on the interval preceding
    # the first positive sample. At the left boundary use the initial value.
    first = max(0, int(starts[0]) - 1)
    result["onset_min"] = float(t[first])
    for label, series in (("observed", truth["I"]), ("predicted", forecast["I"])):
        peak = first + int(np.argmax(series[first:]))
        change = None
        if t[-1] - t[first] >= LATE_MINUTES:
            change = float(series[-1] - np.interp(t[-1] - LATE_MINUTES, t, series))
        result[label] = {
            "peak_time_min": float(t[peak] - t[first]),
            "peak_level": float(series[peak]),
            "rise": float(series[peak] - series[first]),
            "late_change": change,
            "end_level": float(series[-1]),
        }
    for field, key in (
        ("peak_time_min", "peak_time_error_min"),
        ("rise", "rise_error"),
        ("late_change", "late_change_error"),
        ("end_level", "end_level_error"),
    ):
        if result["observed"][field] is not None:
            result[key] = result["predicted"][field] - result["observed"][field]
    return result


def summarize_events(events: Sequence[dict] | Mapping[str, dict]) -> dict:
    """Average events equally, reporting denominators for meal-specific errors."""
    rows = list(events.values()) if isinstance(events, Mapping) else list(events)
    if not rows:
        raise ValueError("Cannot summarize zero events")
    out: dict[str, Any] = {
        "events": len(rows),
        "meal_events": sum(r["meal_count"] > 0 for r in rows),
        "late_events": sum(r["late_change_error"] is not None for r in rows),
        "nmse": float(np.mean([r["nmse"] for r in rows])),
        "target_nmse": {
            k: float(np.mean([r["target_nmse"][k] for r in rows])) for k in TARGETS
        },
    }
    for key, name in (
        ("peak_time_error_min", "peak_time_mae_min"),
        ("rise_error", "rise_mae"),
        ("late_change_error", "late_change_mae"),
        ("end_level_error", "end_level_mae"),
    ):
        values = [abs(r[key]) for r in rows if r[key] is not None]
        out[name] = float(np.mean(values)) if values else None
    return out


def selection_score(summary: dict, insulin_scale: float) -> float:
    """Equal weights on overall NMSE and squared normalized meal-feature MAEs."""
    if not (np.isfinite(insulin_scale) and insulin_scale > 0):
        raise ValueError("Expected a positive fitting-event insulin standard deviation")
    if not summary["meal_events"] or not summary["late_events"]:
        raise ValueError("Selection requires a meal event with a full late window")
    return float(
        np.mean(
            [
                summary["nmse"],
                (summary["peak_time_mae_min"] / LATE_MINUTES) ** 2,
                (summary["rise_mae"] / insulin_scale) ** 2,
                (summary["late_change_mae"] / insulin_scale) ** 2,
            ]
        )
    )
