"""Nominate repeated, poorly predicted excursions for a second fitting pass."""

from __future__ import annotations

from collections import Counter
from math import isfinite

import numpy as np


def _floor(t: np.ndarray, y: np.ndarray, scale: float) -> float:
    """Use observed roughness as an engineering safeguard, not a noise model."""
    floor = max(0.01 * scale, 32 * np.finfo(float).eps * np.max(abs(y)))
    if len(y) < 9:
        return floor
    # Leave each interior observation out of its local linear interpolation.
    fraction = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
    deviations = y[1:-1] - (y[:-2] + fraction * (y[2:] - y[:-2]))
    return max(floor, 4 * float(np.median(abs(deviations))))


def _points(curve: dict, scales: dict) -> list[dict]:
    """Consider one maximum and minimum relative to the observed starting level."""
    t = np.asarray(curve["time"], dtype=float)
    obs, pred = curve["observed"], curve["predicted"]
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not (obs.keys() == pred.keys() == scales.keys())
    ):
        raise ValueError("Require increasing times and matching target channels")
    points = []
    for name, scale in scales.items():
        y, p = (np.asarray(a[name], dtype=float) for a in (obs, pred))
        if y.shape != t.shape or p.shape != t.shape or not np.isfinite([y, p]).all():
            raise ValueError("Require aligned finite observations and predictions")
        floor = _floor(t, y, scale)
        residual = p - y
        for direction, kind in ((1, "peak"), (-1, "dip")):
            change = direction * (y - y[0])
            i = int(np.argmax(change))
            size, error = float(change[i]), float(residual[i])
            if size <= floor or abs(error) <= max(floor, 0.2 * size):
                continue
            # A single bad observation or prediction must not earn extra weight.
            if not any(
                0 < j < len(t)
                and change[j] >= 0.5 * size
                and np.sign(error) * residual[j] >= 0.25 * abs(error)
                for j in (i - 1, i + 1)
            ):
                continue
            points.append(
                {
                    "trajectory_id": curve["trajectory_id"],
                    "target": name,
                    "kind": kind,
                    "index": i,
                    "time": float(t[i]),
                    "endpoint": i == len(t) - 1,
                    "observed": float(y[i]),
                    "predicted": float(p[i]),
                    "error": error,
                    "prominence": size,
                    "floor": float(floor),
                    "priority": abs(error) / size,
                }
            )
    return points


def nominate_features(curves: list[dict], scales: dict) -> list[dict]:
    """Find signed misses recurring on at least two distinct fitting events.

    Priority measures error relative to excursion from the initial reading.
    An endpoint is a witnessed displacement, with no claim of a subsequent turn.
    Only pass the fitting subset's replay and pooled scales to this function.
    """
    ids = [c["trajectory_id"] for c in curves]
    if (
        not ids
        or any(not isinstance(x, str) or not x.startswith("train_") for x in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Require distinct training events")
    if not scales or any(not isfinite(s) or s <= 0 for s in scales.values()):
        raise ValueError("Require positive finite fitting scales")
    points = [p for c in curves for p in _points(c, scales)]

    def key(p):
        return p["target"], p["kind"], p["error"] > 0

    # At most one witness of each kind per target per event.
    count = Counter(map(key, points))
    return sorted(
        (p | {"support": count[key(p)]} for p in points if count[key(p)] >= 2),
        key=lambda p: (-p["priority"], p["target"], p["trajectory_id"], p["index"]),
    )
