"""A causal check for unseen input history and disagreement between forecasts."""

from __future__ import annotations

import numpy as np

from scripts.forecast_all.reference import TIMES, _filters


def _features(event, center, times):
    """Track levels and leaky memories initialized at each input's starting level."""
    t = np.asarray(event["time"], float)
    if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(t).all():
        raise ValueError("Missing or unordered time grid")
    if event["inputs"].keys() != center.keys():
        raise ValueError("Different external inputs")
    if not center:
        return np.empty((len(t), 0))
    v = np.column_stack([np.asarray(event["inputs"][k], float) for k in sorted(center)])
    if len(v) != len(t) or not np.all(np.isfinite(v)):
        raise ValueError("Different forcing grid")
    v -= np.array([center[k] for k in sorted(center)])
    return np.column_stack(
        [v, *(np.vstack([v[0], v[0] + _filters(t, v - v[0], tau)]) for tau in times)]
    )


def extent(events):
    """Coordinate ranges of stimulus histories using only the fitting events."""
    if not events:
        raise ValueError("Missing fitting designs")
    center = {
        k: float(np.median([e["inputs"][k][0] for e in events]))
        for k in events[0]["inputs"]
    }
    duration = float(np.median([e["time"][-1] - e["time"][0] for e in events]))
    times = [a * duration for a in TIMES]
    all_rows = np.vstack([_features(e, center, times) for e in events])
    return {
        "center": center,
        "times": times,
        "upper": np.maximum(0.0, all_rows.max(axis=0)).tolist(),
        "lower": np.minimum(0.0, all_rows.min(axis=0)).tolist(),
    }


def coverage(info, event):
    """Fraction of a ray from the baseline covered by a box at each time.

    The box contains every fitting design. Correlations and combinations may
    still be unsupported inside the box. A fraction is not a probability.
    """
    z = _features(event, info["center"], info["times"])
    if not z.shape[1]:
        return np.ones(z.shape[0])
    high, low = np.asarray(info["upper"]), np.asarray(info["lower"])
    allowed = np.where(z > 0, high, -low)
    seen = np.abs(z)
    # Avoid warnings on exact zero and do not divide in the interior.
    ratio = np.ones_like(seen)
    np.divide(allowed, seen, out=ratio, where=seen > allowed)
    return np.clip(np.min(ratio, axis=1), 0.0, 1.0)


def between(left, right, scales):
    """Distance in post-start root NMSE units, or undefined if not normalized."""
    if not scales or set(scales) != set(left) or set(scales) != set(right):
        raise ValueError("Different targets")
    if any(v <= 0 or not np.isfinite(v) for v in scales.values()):
        return None
    dist = []
    for k in scales:
        if len(left[k]) < 2 or len(left[k]) != len(right[k]):
            raise ValueError("Different grids")
        x = (np.asarray(left[k][1:], float) - np.asarray(right[k][1:], float)) / scales[
            k
        ]
        dist.append(np.mean(x * x))
    return float(np.mean(dist))


def mix(primary, backup, weight):
    """A numerical comparison only. Both constituent forecasts are retained."""
    weight = np.asarray(weight, float)
    if not np.all((weight >= 0) & (weight <= 1)) or set(primary) != set(backup):
        raise ValueError("Invalid blend")
    result = {}
    for name in primary:
        a, b = np.asarray(primary[name], float), np.asarray(backup[name], float)
        if (
            a.ndim != 1
            or a.shape != b.shape
            or len(a) < 2
            or a[0] != b[0]
            or weight.shape not in [(), a.shape]
        ):
            raise ValueError("Incompatible starts or grid")
        mid = a + (1.0 - weight) * (b - a)
        mid = np.where(weight == 0, b, mid)
        result[name] = mid.tolist()
    return result
