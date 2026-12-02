"""Score first-meal and fasting insulin on observed training schedules."""

from __future__ import annotations

import numpy as np

from scripts import t2_paired_peak_scores as paired
from scripts.t2_meal_revision_fits import INFUSION, MEAL

WINDOW_MIN = 120.0
FASTING_RMSE_LIMIT = 5.0


def first_meal_window(time, rate) -> dict | None:
    """Integrate the first pulse under piecewise-linear interpolation."""
    t, u = np.asarray(time, dtype=float), np.asarray(rate, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or t.shape != u.shape
        or not np.isfinite([t, u]).all()
        or np.any(np.diff(t) <= 0)
        or np.any(u < 0)
    ):
        raise ValueError("Expected increasing times and finite, nonnegative meal rates")
    active = u > 0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    if not len(starts):
        return None
    first = max(0, starts[0] - 1)
    last_positive = np.flatnonzero(active & ~np.r_[active[1:], False])[0]
    stop = min(len(t) - 1, last_positive + 1)
    end = min(t[-1], t[first] + WINDOW_MIN)
    if len(starts) > 1:
        end = min(end, t[starts[1] - 1])
    dose = np.sum(
        (u[first:stop] + u[first + 1 : stop + 1]) * np.diff(t[first : stop + 1]) / 2
    )
    return {"onset": float(t[first]), "end": float(end), "dose_g": float(dose)}


def _rise(time, series, onset: float, end: float) -> float:
    """Include a linearly interpolated right endpoint on irregular grids."""
    t, y = np.asarray(time), np.asarray(series)
    in_window = y[(t >= onset) & (t <= end)]
    maximum = max(np.max(in_window), np.interp(end, t, y))
    return float(maximum - np.interp(onset, t, y))


def measure(row: dict, pred: dict, variances: dict) -> dict:
    """Extend the original peak and checklist scores on the same trajectory."""
    score = paired.measure(row, pred, variances)
    t = np.asarray(row["time"])
    observed, predicted = (np.asarray(v["I"]) for v in (row["targets"], pred))
    first = first_meal_window(t, row["inputs"][MEAL])
    fasting = None
    if first is not None:
        actual, forecast = (
            _rise(t, y, first["onset"], first["end"]) for y in (observed, predicted)
        )
        error, tolerance = forecast - actual, max(5.0, 0.10 * actual)
        first.update(
            observed_rise=actual,
            predicted_rise=forecast,
            signed_error=error,
            abs_error=abs(error),
            tolerance=tolerance,
            passed=abs(error) <= tolerance,
        )
    elif not np.any(row["inputs"][INFUSION]):
        err = (predicted - observed)[1:]
        late = err[t[1:] >= t[-1] - 60.0]
        fasting = {
            "insulin_rmse": float(np.sqrt(np.mean(err**2))),
            "last_hour_insulin_rmse": float(np.sqrt(np.mean(late**2))),
            "end_signed_error": float(err[-1]),
            "end_abs_error": float(abs(err[-1])),
            "sample_count": len(err),
            "last_hour_sample_count": len(late),
        }
    return score | {"first_meal": first, "fasting": fasting}


def _rise_summary(meals: list[dict]) -> dict:
    return {
        "applicable": len(meals),
        "matched": sum(m["passed"] for m in meals),
        "mae": float(np.mean([m["abs_error"] for m in meals])) if meals else None,
    }


def summarize(rows: dict, events: dict) -> dict:
    """Group first-meal amplitudes by dose and preserve the prior assessment."""
    groups = paired.summarize(rows, events)
    for group in groups.values():
        ids = group["event_nmse"]
        meals = [
            events[i]["first_meal"] for i in ids if events[i]["first_meal"] is not None
        ]
        doses = {}
        for meal in meals:
            # Round off floating point integration errors in the gram-dose labels.
            doses.setdefault(
                f"{meal['dose_g']:.6f}".rstrip("0").rstrip("."), []
            ).append(meal)
        group["first_meal"] = _rise_summary(meals) | {
            "by_first_dose": {g: _rise_summary(m) for g, m in doses.items()}
        }
        fasting = {
            i: events[i]["fasting"] for i in ids if events[i]["fasting"] is not None
        }
        fs = list(fasting.values())
        group["fasting"] = {
            "event_count": len(fs),
            "insulin_rmse": _pooled_rmse(fs, "insulin_rmse", "sample_count"),
            "last_hour_insulin_rmse": _pooled_rmse(
                fs, "last_hour_insulin_rmse", "last_hour_sample_count"
            ),
            "end_level_mae": float(np.mean([s["end_abs_error"] for s in fs]))
            if fs
            else None,
            "last_hour_rmse_failures": sorted(
                i
                for i, v in fasting.items()
                if v["last_hour_insulin_rmse"] > FASTING_RMSE_LIMIT
            ),
        }
    return groups


def _pooled_rmse(events: list[dict], key: str, count: str) -> float | None:
    if not events:
        return None
    return float(
        np.sqrt(
            np.average(
                [e[key] ** 2 for e in events], weights=[e[count] for e in events]
            )
        )
    )
