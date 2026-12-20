"""Compare prominent extrema with no fixed count threshold in the loss."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks


def _area(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Sweep through all times when a peak enters the prefix.

    Each bin of heights between consecutive prominences has constant counts.
    For k extrema this takes O(k^2) time and O(k) memory after peak finding.
    """
    events = []
    for curve, sign in [(x, 1), (y, -1)]:
        indices, properties = find_peaks(curve, prominence=0.0)
        events.extend(
            (int(i), h, sign)
            for i, h in zip(indices, properties["prominences"], strict=True)
        )
    if not events:
        return 0.0
    levels = np.unique([h for _, h, _ in events])
    heights = np.diff(levels, prepend=0.0)
    points = [(i, int(np.searchsorted(levels, h)) + 1, s) for i, h, s in events]
    prefix = np.zeros(len(levels), dtype=np.int64)
    suffix = prefix.copy()
    for _, j, s in points:
        suffix[:j] += s
    previous = 0
    area = 0.0
    for i, j, s in sorted(points):
        area += (t[i] - t[previous]) * (heights @ (np.abs(prefix) + np.abs(suffix)))
        prefix[:j] += s
        suffix[:j] -= s
        previous = i
    area += (t[-1] - t[previous]) * (heights @ np.abs(prefix))
    return float(area)


def discrepancy(time, observation, forecast, sd: float) -> float:
    """Return the integrated discrepancy of both interior extrema counts."""
    t, a, b = (np.asarray(v, float) for v in (time, observation, forecast))
    if (
        t.ndim != 1
        or len(t) < 2
        or t.shape != a.shape
        or a.shape != b.shape
        or not np.isfinite([t, a, b]).all()
        or not np.all(np.diff(t) > 0)
        or not math.isfinite(sd)
        or sd <= 0
    ):
        raise ValueError("Expected aligned finite records with positive time and scale")
    t = (t - t[0]) / (t[-1] - t[0])
    return (_area(t, a, b) + _area(t, -a, -b)) / sd


def by_event(contract: dict, rows: list[dict], curves: list[dict]) -> dict:
    """Evaluate every target on every fitting event with an observed pulse."""
    turns = {}
    for row, f in zip(rows, curves, strict=True):
        name = row["trajectory_id"]
        signal = contract["driver"]["events"].get(name)
        if signal is None:
            continue
        start = signal["onset"]
        turns[name] = {
            key: discrepancy(
                row["time"][start:],
                obs[start:],
                f[key][start:],
                contract["scales"][key],
            )
            for key, obs in row["targets"].items()
        }
    if not turns:
        raise ValueError("No active fitting schedules")
    return turns
