"""Recover a coordinate from already observed public histories, without forecasting."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from . import decision
from .geometry import norm

LAGS = (1, 2, 4, 8)


def changes(clock: np.ndarray, x: np.ndarray, lag: int) -> np.ndarray:
    """Slope to the current value. No previous event, future value or padding."""
    t, v = np.asarray(clock, float), np.asarray(x, float)
    if (
        t.ndim != 1
        or v.ndim != 1
        or len(t) < 2
        or v.shape != t.shape
        or not np.isfinite(v).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or type(lag) is not int
        or lag < 1
    ):
        raise ValueError("Expected two aligned finite vectors and a positive lag")
    before = np.maximum(0, np.arange(1, len(t)) - min(lag, len(t)))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        return np.r_[0.0, (v[1:] - v[before]) / (t[1:] - t[before])]


def menu(
    matrix: np.ndarray, lengths: list[int]
) -> tuple[dict[tuple[int, str, int], np.ndarray], list[int]]:
    """Clock first. Every other column is treated identically.

    Domain checks apply to the supplied public trace. No future samples are
    used as feature values. Eligibility uses the full public domain, so this
    is a retrospective assessment, not an online selection protocol.
    """
    x = np.asarray(matrix, float)
    if (
        x.ndim != 2
        or x.shape[1] < 2
        or not lengths
        or any(type(n) is not int or n < 2 for n in lengths)
        or sum(lengths) != len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Use aligned public traces, time and event sizes")
    invalid = []
    bounds = np.cumsum([0, *lengths]).tolist()
    spans = [slice(a, b) for a, b in pairwise(bounds)]
    out = {}
    for j, v in enumerate(x.T[1:]):
        inputs = {"raw": v}
        if np.all(v > 0) or np.all(v < 0):
            inputs["log"] = np.log(np.abs(v))
        else:
            invalid.append(j)
        for name, w in inputs.items():
            for lag in LAGS:
                out[j, name, lag] = np.concatenate(
                    [changes(x[s, 0], w[s], lag) for s in spans]
                )
    return out, invalid


def score(
    feature: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    pilot: list[int],
    indices: list[int],
    starts: np.ndarray,
    unit: float,
) -> dict:
    """Estimate signed maps separately to the extra measurement and the state.

    Sensor error is in pilot units. State error uses the SD of that fitted
    coordinate on the compared positions, keeping the two claims separate.
    """
    n = len(y)
    if (
        not 0 < unit < math.inf
        or any(u.shape != (n,) for u in (y, feature, z, starts))
        or starts.dtype != np.bool_
        or not pilot
        or not indices
        or len(set(pilot + indices)) != len(pilot + indices)
        or any(i < 0 or i >= n for i in pilot + indices)
    ):
        raise ValueError("Expected aligned arrays and disjoint events")
    f = feature[indices]
    sensor = y[indices]
    state = z[indices]
    live = ~starts[indices]
    try:
        a = decision.calibrate(f, sensor, f)
        b = decision.calibrate(f, state, f)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return {"status": "unresolved"}
    state_rms = float(norm(state - state.mean()) / math.sqrt(len(state)))
    without = (
        float(norm((a.prediction - sensor)[live]) / math.sqrt(live.sum()) / unit)
        if live.any()
        else None
    )
    try:
        earlier = decision.calibrate(feature[pilot], y[pilot], f)
        transfer = float(norm(earlier.prediction - sensor) / math.sqrt(len(f)) / unit)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        transfer = None
    return {
        "status": "measured",
        "rank": a.rank,
        "sensor": a.rms_pilot / unit,
        "map": [a.intercept, *a.slopes],
        "excluding_starts": without,
        "pilot_transfer": transfer,
        "state": b.rms_pilot / state_rms if state_rms and np.ptp(state) else None,
    }
