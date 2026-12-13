"""Check absolute insulin peak times for single meals without external insulin."""

from statistics import median

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.meal_revision_metrics import (
    INFUSION,
    MEAL,
    _meal_events,
    _peak,
)
from autoformalism.search.topology_compatibility import CompleteTrajectory

TOLERANCE_MIN = 10.0
MIN_PROMINENCE = 1.0  # pmol/L, an engineering floor for the T2 diagnostic


def _time(t: np.ndarray, y: np.ndarray) -> tuple[float | None, str | None]:
    """Require an interior maximum with both a rise and a fall after onset."""
    i, high, unique = _peak(y)
    if not unique:
        return None, "tied"
    if i in (0, len(t) - 1):
        return None, "boundary"
    if high - max(y[0], y[-1]) <= MIN_PROMINENCE:
        return None, "small"
    return float(t[i]), None


def _event(row: CompleteTrajectory, curve: dict) -> dict:
    t = np.asarray(row.time)
    p = np.asarray(curve["predicted"]["I"], dtype=float)
    y = np.asarray(row.targets["I"])
    if (
        not np.array_equal(t, curve["time"])
        or not np.array_equal(y, curve["observed"]["I"])
        or p.shape != t.shape
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected a finite replay aligned to the fitting event")
    rates = np.asarray(row.inputs[MEAL])
    meals = _meal_events(t, rates)
    record = {
        "meal_events": meals,
        "meal_g": meals[0]["dose_g"] if len(meals) == 1 else None,
        "meal_onset_min": meals[0]["start_min"] if len(meals) == 1 else None,
        "group_id": None,
        "observed_time": None,
        "predicted_time": None,
        "error_minutes": None,
        "early": None,
        "reason": None,
    }
    if any(row.inputs[INFUSION]):
        return record | {"reason": "infusion"}
    if len(meals) != 1:
        return record | {"reason": "multiple_meals" if meals else "no_meal"}
    # Overlapping pulses can form a single positive run. Verify the public
    # triangle, including the onset and completion knots and supplied area.
    onset = record["meal_onset_min"]
    dose = record["meal_g"]
    triangle = (dose / 5) * np.maximum(0, 1 - abs(t - onset - 5) / 5)
    if meals[0]["end_min"] != onset + 10 or not np.allclose(
        rates, triangle, rtol=1e-10, atol=1e-12
    ):
        return record | {"reason": "ambiguous_meal"}
    start = int(np.searchsorted(t, onset))
    for field, levels in (("observed", y), ("predicted", p)):
        peak, issue = _time(t[start:], levels[start:])
        if issue:
            return record | {"reason": f"{field}_{issue}"}
        record[field + "_time"] = peak
        if field == "observed":
            record["group_id"] = f"{dose:.6f}g"
    error = record["predicted_time"] - record["observed_time"]
    return record | {"error_minutes": error, "early": error < -TOLERANCE_MIN}


def timing(rows: list[dict], curves: list[dict]) -> dict:
    """Count each single-meal dose once, requiring agreement over onset shifts.

    Supply only fitting rows and their replay. A missing forecast peak prevents
    its dose from voting early and leaves the observed denominator unchanged.
    """
    training = solver._rows(rows, "train")
    index = {c["trajectory_id"]: c for c in curves}
    if len(index) != len(curves) or index.keys() != {r.trajectory_id for r in training}:
        raise ValueError("Expected exactly one replay per fitting event")
    events = {
        r.trajectory_id: _event(r, index[r.trajectory_id])
        for r in sorted(training, key=lambda r: r.trajectory_id)
    }
    groups = {}
    for key, event in events.items():
        if (dose := event["group_id"]) is not None:
            groups.setdefault(dose, {"events": []})["events"].append(key)
    medians = []
    for group in groups.values():
        members = [events[k] for k in group["events"]]
        errors = [e["error_minutes"] for e in members]
        group["median_error_minutes"] = None if None in errors else median(errors)
        group["early"] = all(e["early"] for e in members)
        if group["median_error_minutes"] is not None:
            medians.append(group["median_error_minutes"])
    early = sum(g["early"] for g in groups.values())
    return {
        "policy": {
            "early_by_more_than_min": TOLERANCE_MIN,
            "rise_and_fall_above_pmol_L": MIN_PROMINENCE,
            "grouping": "One vote per dose to 6 decimals, all onset shifts must agree",
            "recurrence": "At least two doses and a strict majority of eligible doses",
        },
        "events": events,
        "groups": groups,
        "eligible_groups": len(groups),
        "measured_groups": len(medians),
        "early_groups": early,
        "recurring_early": early >= 2 and 2 * early > len(groups),
        "median_error_minutes": median(medians) if medians else None,
    }
