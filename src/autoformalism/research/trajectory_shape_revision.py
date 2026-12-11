"""Measure whole-event shape and direct one revision from paired training forecasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from statistics import fmean

import numpy as np
from scipy.signal import find_peaks

# Dimensionless engineering tolerances applied to each observed target.
SHAPE_POLICY = {
    "absolute_floor_training_sd": 0.10,
    "excursion_tolerance_fraction": 0.20,
    "prominence_fraction": 0.10,
    "timing_tolerance_duration": 0.05,
    "terminal_window_duration": 0.20,
    "minimum_events": 2,
    "max_mean_nmse_increase": 0.01,
    "feature_order": [
        "excursion",
        "turn_count",
        "turn_timing",
        "turn_magnitude",
        "terminal_level",
        "late_change",
        "quiet_level",
        "stable_tail",
    ],
}
Evidence = Mapping[str, Mapping[str, dict]]


def _turns(time: np.ndarray, values: np.ndarray, prominence: float) -> list[dict]:
    """Return signed interior extrema, locating plateaus in physical time."""
    turns = []
    for sign, name in [(1, "peak"), (-1, "valley")]:
        idx, props = find_peaks(sign * values, prominence=prominence, plateau_size=True)
        for j, left, right in zip(
            idx, props["left_edges"], props["right_edges"], strict=True
        ):
            turns.append(
                {
                    "kind": name,
                    "time": float((time[left] + time[right]) / 2),
                    "level": float(values[j]),
                }
            )
    return sorted(turns, key=lambda item: item["time"])


def measure_shape(
    time: Sequence[float],
    observed: Sequence[float],
    predicted: Sequence[float],
    scale: float,
) -> dict:
    """Compare complete sampled curves on their shared grid using a fitting-only SD.

    Thresholds and applicability derive solely from the observation and fitting
    scale. A stable tail describes a measured interval, not an ODE equilibrium.
    Unmatched prominent turns fail the timing and level checks when measurable.
    """
    t, y, p = (np.asarray(x, dtype=float) for x in (time, observed, predicted))
    if (
        t.ndim != 1
        or t.size < 3
        or t.shape != y.shape
        or t.shape != p.shape
        or not all(np.isfinite(a).all() for a in (t, y, p))
        or not np.all(np.diff(t) > 0)
        or not isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(
            "Need finite aligned curves, increasing times and a positive fitting SD"
        )
    cfg = SHAPE_POLICY
    floor = cfg["absolute_floor_training_sd"] * scale
    span, forecast_span = float(np.ptp(y)), float(np.ptp(p))
    quiet = span <= floor
    level_tol = max(floor, cfg["excursion_tolerance_fraction"] * span)
    prominence = max(floor, cfg["prominence_fraction"] * span)
    duration = float(t[-1] - t[0])
    time_tol = cfg["timing_tolerance_duration"] * duration
    reference, forecast = (_turns(t, v, prominence) for v in (y, p))
    aligned = [v["kind"] for v in reference] == [v["kind"] for v in forecast]
    timing_errors, height_errors = [], []
    if aligned:
        for a, b in zip(reference, forecast, strict=True):
            timing_errors.append(b["time"] - a["time"])
            height_errors.append(b["level"] - a["level"])
    start = t[-1] - cfg["terminal_window_duration"] * duration
    # Require at least one actual interval in this region before describing its shape.
    tail_covered = np.count_nonzero(t >= start) >= 2

    def tail(v):
        return np.r_[np.interp(start, t, v), v[t > start]]

    late_y, late_p = tail(y), tail(p)
    change_y, change_p = (float(v[-1] - v[0]) for v in (late_y, late_p))
    stable_tail = tail_covered and np.ptp(late_y) <= floor
    features = {
        "excursion": None if quiet else bool(abs(forecast_span - span) <= level_tol),
        "turn_count": aligned,
        "turn_timing": (aligned and all(abs(e) <= time_tol for e in timing_errors))
        if reference
        else None,
        "turn_magnitude": (aligned and all(abs(e) <= level_tol for e in height_errors))
        if reference
        else None,
        "terminal_level": bool(abs(p[-1] - y[-1]) <= level_tol),
        "late_change": bool(abs(change_p - change_y) <= level_tol)
        if tail_covered and not quiet
        else None,
        "quiet_level": bool(np.max(np.abs(p - y)) <= floor and forecast_span <= floor)
        if quiet
        else None,
        "stable_tail": bool(
            np.ptp(late_p) <= floor and np.max(np.abs(late_p - late_y)) <= floor
        )
        if stable_tail and not quiet
        else None,
    }
    return {
        "features": features,
        "joint_pass": all(v for v in features.values() if v is not None),
        "nmse": float(np.mean(((p - y) / scale) ** 2)),
        "witnesses": {
            "observed_range": span,
            "predicted_range": forecast_span,
            "prominence": prominence,
            "time_tolerance": time_tol,
            "level_tolerance": level_tol,
            "absolute_floor": floor,
            "observed_turns": reference,
            "predicted_turns": forecast,
            "turn_time_errors": timing_errors,
            "turn_level_errors": height_errors,
            "terminal_error": float(p[-1] - y[-1]),
            "tail_start": float(start),
            "tail_covered": bool(tail_covered),
            "observed_late_change": change_y,
            "predicted_late_change": change_p,
            "observed_tail_range": float(np.ptp(late_y)),
            "predicted_tail_range": float(np.ptp(late_p)),
        },
    }


def _training(evidence: Evidence) -> None:
    """Require like-for-like named shape features and real training events."""
    if not evidence or any(not values for values in evidence.values()):
        raise ValueError("Empty training evidence")
    for target, values in evidence.items():
        if not isinstance(target, str) or not target:
            raise ValueError("Require a named target equation")
        for event, row in values.items():
            if not event.startswith("train_"):
                raise ValueError("Only train_* events may guide revisions")
            if not isfinite(row["nmse"]) or row["nmse"] < 0:
                raise ValueError("Invalid training NMSE")
            features = row["features"]
            if set(features) != set(SHAPE_POLICY["feature_order"]) or any(
                v is not None and type(v) is not bool for v in features.values()
            ):
                raise ValueError(
                    "Shape features must be aligned booleans or inapplicable"
                )


def diagnose(evidence: Evidence) -> dict:
    """Select an observed receiving equation from replicated whole-event failures.

    Prioritize number of failed events, then failure fraction among measurable
    events, the registered feature order and target ID. This identifies where
    errors appear. It cannot establish their upstream cause.
    """
    _training(evidence)
    rows, protected = [], {}
    for target, values in sorted(evidence.items()):
        protected[target] = {
            event: [k for k, v in row["features"].items() if v is True]
            for event, row in sorted(values.items())
        }
        for priority, key in enumerate(SHAPE_POLICY["feature_order"]):
            failed = sorted(e for e, r in values.items() if r["features"][key] is False)
            n = sum(r["features"][key] is not None for r in values.values())
            if failed:
                rows.append(
                    {
                        "target": target,
                        "feature": key,
                        "failed_events": failed,
                        "assessed": n,
                        "priority": priority,
                    }
                )
    rows.sort(
        key=lambda r: (
            -len(r["failed_events"]),
            -len(r["failed_events"]) / r["assessed"],
            r["priority"],
            r["target"],
        )
    )
    choice = (
        rows[0]
        if rows and len(rows[0]["failed_events"]) >= SHAPE_POLICY["minimum_events"]
        else {}
    )
    return {
        "target": choice.get("target"),
        "feature": choice.get("feature"),
        "status": "revise" if choice else "no_repeated_failure",
        "failures": rows,
        "protected": protected,
        "discovery_events": sorted(
            {event for values in evidence.values() for event in values}
        ),
    }


def compare_protected_features(base: Evidence, child: Evidence) -> dict:
    """Check every previously satisfied feature and per-target average NMSE."""
    _training(base)
    _training(child)
    if set(child) != set(base) or any(set(child[t]) != set(base[t]) for t in base):
        raise ValueError("Missing or extra targets or training events")
    lost, gained = [], []
    drifts = {}
    for t, events in sorted(base.items()):
        for event, row in sorted(events.items()):
            for k, old in row["features"].items():
                new = child[t][event]["features"][k]
                if (new is None) != (old is None):
                    raise ValueError("Inconsistent feature applicability")
                cell = {"target": t, "event": event, "feature": k}
                if old is True and new is False:
                    lost.append(cell)
                if old is False and new is True:
                    gained.append(cell)
        drifts[t] = fmean(child[t][e]["nmse"] - base[t][e]["nmse"] for e in events)
    safe_nmse = max(drifts.values()) <= SHAPE_POLICY["max_mean_nmse_increase"] + 1e-12
    return {
        "eligible": not lost and safe_nmse,
        "lost": lost,
        "gained": gained,
        "nmse_change_by_target": drifts,
        "nmse_guard_passed": safe_nmse,
    }


def compare_features(
    base: Evidence, child: Evidence, target: str, feature: str
) -> dict:
    """Require a replicated repair of the diagnosed error as well as protection."""
    if target not in base or feature not in SHAPE_POLICY["feature_order"]:
        raise ValueError("Unrecognized target or feature")
    result = compare_protected_features(base, child)
    fixed = [
        cell["event"]
        for cell in result["gained"]
        if cell["target"] == target and cell["feature"] == feature
    ]
    return result | {
        "fixed_events": fixed,
        "eligible": result["eligible"] and len(fixed) >= SHAPE_POLICY["minimum_events"],
    }


def select_revision(
    parent_id: str, candidates: Mapping[str, Evidence], diagnosis: dict
) -> dict:
    """Use disjoint confirmation events to accept an edit or retain the parent."""
    base = candidates[parent_id]
    _training(base)
    if set(diagnosis["discovery_events"]) & {
        e for events in base.values() for e in events
    }:
        raise ValueError("Diagnosis and confirmation require different training events")
    target, feature = diagnosis["target"], diagnosis["feature"]
    if target is None and feature is None:
        return {
            "selected": parent_id,
            "comparisons": {},
            "reason": "no_repeated_failure",
        }
    if target not in base or feature not in SHAPE_POLICY["feature_order"]:
        raise ValueError("Unrecognized diagnosis")
    comparisons, winners = {}, []
    for key in sorted(set(candidates) - {parent_id}):
        try:
            result = compare_features(base, candidates[key], target, feature)
        except (KeyError, ValueError) as exc:
            result = {"eligible": False, "reason": str(exc)}
        comparisons[key] = result
        if result["eligible"]:
            winners.append(
                (
                    -len(result["fixed_events"]),
                    -len(result["gained"]),
                    fmean(result["nmse_change_by_target"].values()),
                    key,
                )
            )
    return {
        "selected": min(winners)[-1] if winners else parent_id,
        "comparisons": comparisons,
        "reason": "protected_revision" if winners else "no_protected_revision",
    }
