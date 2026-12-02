"""Match the size and timing of the insulin rise within its first meal window."""

from __future__ import annotations

import numpy as np

from scripts import t2_first_meal_scores as previous
from scripts.t2_paired_peak_scores import TOLERANCE_MIN


def phase_times(onset: float, end: float) -> np.ndarray:
    """Return observation times at the four quarter points of the window."""
    if not np.isfinite([onset, end]).all() or end <= onset:
        raise ValueError("Expected a positive finite first-meal window")
    return np.linspace(onset, end, 5)[1:]


def sampled_rises(time, insulin, onset: float, phases: np.ndarray) -> np.ndarray:
    """Interpolate the rise above onset at fixed times within the observed horizon."""
    time, insulin = np.asarray(time), np.asarray(insulin)
    if (
        time.ndim != 1
        or time.size < 2
        or time.shape != insulin.shape
        or not np.isfinite(insulin).all()
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or not time[0] <= onset <= time[-1]
        or not np.all((phases >= onset) & (phases <= time[-1]))
    ):
        raise ValueError("Phase observations must be finite and inside the trajectory")
    return np.interp(phases, time, insulin) - np.interp(onset, time, insulin)


def _peak(time, insulin, onset: float, end: float) -> dict:
    """Keep both boundaries and report the extent of numerically tied maxima."""
    times = np.r_[onset, time[(time > onset) & (time < end)], end]
    values = np.interp(times, time, insulin)
    peaks = times[np.isclose(values, values.max(), atol=1e-12, rtol=1e-12)]
    return {
        "earliest": float(peaks[0]),
        "latest": float(peaks[-1]),
        "maximizing_samples": len(peaks),
        "boundary": bool(peaks[0] == onset or peaks[-1] == end),
    }


def measure(row: dict, predictions: dict, variances: dict) -> dict:
    """Add early and late excursions, with the earlier criteria preserved."""
    score = previous.measure(row, predictions, variances)
    m = score["first_meal"]
    if m is None:
        return score | {"first_profile": None}
    onset, end, tol = m["onset"], m["end"], m["tolerance"]
    phases = phase_times(onset, end)
    t = np.asarray(row["time"])
    truth, forecast = (np.asarray(r["I"]) for r in (row["targets"], predictions))
    obs, pred = (sampled_rises(t, y, onset, phases) for y in (truth, forecast))
    a, b = (_peak(t, y, onset, end) for y in (truth, forecast))
    err = pred - obs
    early = bool(np.all(abs(err[:2]) <= tol))
    late = bool(np.all(abs(err[2:]) <= tol))
    delta = b["earliest"] - a["earliest"]
    joint = bool(m["passed"] and abs(delta) <= TOLERANCE_MIN)
    return score | {
        "first_profile": {
            "phase_times": phases.tolist(),
            "observed_rises": obs.tolist(),
            "predicted_rises": pred.tolist(),
            "phase_errors": err.tolist(),
            "phase_tolerance": tol,
            "early_passed": early,
            "late_passed": late,
            "phases_passed": early and late,
            "observed_peak": a,
            "predicted_peak": b,
            "peak_time_error_min": delta,
            "amplitude_and_peak_time_passed": joint,
            "all_passed": early and late and joint,
        }
    }


def summarize(rows: dict, events: dict) -> dict:
    """Summarize early and late errors separately over whole meal events."""
    groups = previous.summarize(rows, events)
    for group in groups.values():
        profiles = [
            events[i]["first_profile"]
            for i in group["event_nmse"]
            if events[i]["first_profile"] is not None
        ]
        err = np.array([abs(np.array(p["phase_errors"])) for p in profiles])
        group["first_profile"] = {
            "applicable": len(profiles),
            **{
                k: sum(p[k] for p in profiles)
                for k in (
                    "early_passed",
                    "late_passed",
                    "phases_passed",
                    "amplitude_and_peak_time_passed",
                    "all_passed",
                )
            },
            "early_mae": float(err[:, :2].mean()) if profiles else None,
            "late_mae": float(err[:, 2:].mean()) if profiles else None,
            "peak_time_mae_min": float(
                np.mean([abs(p["peak_time_error_min"]) for p in profiles])
            )
            if profiles
            else None,
        }
    return groups
