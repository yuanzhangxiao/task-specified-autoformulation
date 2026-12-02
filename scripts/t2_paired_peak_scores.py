"""Score glucose and insulin peak timing on the same postmeal observation window."""

from __future__ import annotations

import numpy as np

from scripts import run_t2_compact_meal as checklist
from scripts.refit_t2_compact_meal import aggregate_groups

TOLERANCE_MIN = 10.0


def peak_pair(time: np.ndarray, targets: dict, start: int) -> dict:
    """Report sampled dominant peaks; mark boundary and tied maxima explicitly."""
    window = time[start:]
    peaks = {}
    for name in ("Gp", "I"):
        y = np.asarray(targets[name], dtype=float)[start:]
        maxima = np.flatnonzero(y == y.max())
        first, last = int(maxima[0]), int(maxima[-1])
        if len(maxima) > 1:
            status = "tied"
        elif first == 0 or last == len(window) - 1:
            status = "boundary"
        else:
            status = "interior"
        peaks[name] = {
            "time_min": float(window[first]),
            "last_max_time_min": float(window[last]),
            "status": status,
        }
    valid = all(v["status"] == "interior" for v in peaks.values())
    peaks["lag_min"] = (
        peaks["I"]["time_min"] - peaks["Gp"]["time_min"] if valid else None
    )
    return peaks


def measure(row: dict, pred: dict, variances: dict) -> dict:
    """Add signed peak-time errors to the existing full T2 meal checklist."""
    score = checklist.measure(row, pred, variances)
    result = {
        "observed": None,
        "forecast": None,
        "applicable": False,
        "glucose_error_min": None,
        "insulin_error_min": None,
        "lag_error_min": None,
        "all_within_10": None,
        "all_checks_and_timing": None,
    }
    if score["meal_count"]:
        time = np.asarray(row["time"])
        start = int(np.searchsorted(time, score["onset_min"]))
        obs, forecast = (peak_pair(time, v, start) for v in (row["targets"], pred))
        result.update(
            observed=obs, forecast=forecast, applicable=obs["lag_min"] is not None
        )
        for target, key in (("Gp", "glucose_error_min"), ("I", "insulin_error_min")):
            if obs[target]["status"] == forecast[target]["status"] == "interior":
                result[key] = forecast[target]["time_min"] - obs[target]["time_min"]
        if result["applicable"]:
            if forecast["lag_min"] is not None:
                result["lag_error_min"] = forecast["lag_min"] - obs["lag_min"]
            good = all(
                result[k] is not None and abs(result[k]) <= TOLERANCE_MIN
                for k in ("glucose_error_min", "insulin_error_min", "lag_error_min")
            )
            result.update(
                all_within_10=good,
                all_checks_and_timing=good and score["complete_with_peaks"],
            )
    return score | {"paired_peaks": result}


def summarize(rows: dict, events: dict) -> dict:
    """Count missing predicted peaks as misses wherever both observed peaks exist."""
    groups = aggregate_groups(rows, events)
    for group in groups.values():
        entries = {i: events[i]["paired_peaks"] for i in group["event_nmse"]}
        measurable = {i: p for i, p in entries.items() if p["applicable"]}
        pairs = [p for p in measurable.values() if p["lag_error_min"] is not None]
        counts = {
            "applicable": len(measurable),
            "predicted_pairs": len(pairs),
            "all_within_10": sum(bool(p["all_within_10"]) for p in measurable.values()),
            "all_checks_and_timing": sum(
                bool(p["all_checks_and_timing"]) for p in measurable.values()
            ),
            "observed_pair_unavailable": sorted(
                i for i, p in entries.items() if p["observed"] and not p["applicable"]
            ),
            "forecast_pair_unavailable": sorted(
                i for i, p in measurable.items() if p["lag_error_min"] is None
            ),
        }
        for name in ("glucose", "insulin", "lag"):
            values = [
                abs(p[name + "_error_min"])
                for p in measurable.values()
                if p[name + "_error_min"] is not None
            ]
            counts[name + "_within_10"] = sum(v <= TOLERANCE_MIN for v in values)
            counts[name + "_mae_min"] = float(np.mean(values)) if values else None
            counts[name + "_mae_n"] = len(values)
        group["paired_peaks"] = counts
    return groups
