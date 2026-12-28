"""Exact worst-error test for monotone measurement with uncertain coordinates.

See docs/PHASE_C_SENSOR_ORDER.md. The theorem treats the supplied observation
and interval endpoints as fixed binary values. Optional integration sensitivity
bands are empirical, without a guarantee of enclosing a true ODE solution.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np


def _sweep(left: np.ndarray, right: np.ndarray, values: list[int]):
    """For each right-hand sample retain the largest forced predecessor."""
    first = sorted(range(len(left)), key=right.__getitem__)
    end = 0
    peak = None
    max_gap = 0
    example = None
    for j in sorted(range(len(left)), key=left.__getitem__):
        while end < len(first) and right[first[end]] <= left[j]:
            i = first[end]
            if peak is None or values[i] > values[peak]:
                peak = i
            end += 1
        if peak is not None and values[peak] - values[j] > max_gap:
            max_gap = values[peak] - values[j]
            example = (peak, j)
    return max_gap, example


def radius(left, right, sensor) -> dict:
    """Return the exact rational radius and one witness per link orientation."""
    lo, hi, y = (np.array(x, dtype=float) for x in (left, right, sensor))
    if (
        lo.ndim != 1
        or not len(lo)
        or lo.shape != hi.shape
        or lo.shape != y.shape
        or not np.isfinite([lo, hi, y]).all()
        or np.any(hi < lo)
    ):
        raise ValueError("Need aligned, finite closed intervals and observations")
    ratios = [float(v).as_integer_ratio() for v in y]
    unit = max(q for _, q in ratios)
    v = [p * (unit // q) for p, q in ratios]
    spread = max(v) - min(v)
    directions = {}
    cost = {}
    for label, values in (("increasing", v), ("decreasing", [-a for a in v])):
        gap, example = _sweep(lo, hi, values)
        r = Fraction(gap, 2 * unit)
        cost[label] = gap
        directions[label] = {
            "error": float(r),
            "exact_error": str(r),
            "fraction_of_range": float(Fraction(gap, 2 * spread)) if spread else None,
            "pair": None
            if example is None
            else [
                {
                    "index": i,
                    "low": float(lo[i]),
                    "high": float(hi[i]),
                    "observation": float(y[i]),
                }
                for i in example
            ],
        }
    best = min(cost.values())
    return {
        "status": "informative" if spread else "constant_sensor",
        "orientations": [k for k, gap in cost.items() if gap == best],
        "error": float(Fraction(best, 2 * unit)),
        "fraction_of_range": float(Fraction(best, 2 * spread)) if spread else None,
        "exact_link_excluded": bool(best),
        "directions": directions,
    }


def sensitivity(original, refined, sensor) -> dict:
    """Allow one extra mesh difference and a floating point allowance."""
    a, b = (np.asarray(v, dtype=float) for v in (original, refined))
    if a.shape != b.shape or not a.size or a.ndim != 1:
        raise ValueError("Mismatched trajectories")
    scale = float(np.max(np.abs([a, b])))
    with np.errstate(over="raise", invalid="raise"):
        padding = np.abs(a - b) + 128 * np.finfo(float).eps * scale
        low = np.nextafter(np.minimum(a, b) - padding, -np.inf)
        high = np.nextafter(np.maximum(a, b) + padding, np.inf)
    fixed = radius(a, a, sensor)
    relaxed = radius(low, high, sensor)
    for k, d in fixed["directions"].items():
        if Fraction(relaxed["directions"][k]["exact_error"]) > Fraction(
            d["exact_error"]
        ):
            raise ValueError("Relaxation cannot increase the violation")
    return {
        "fixed": fixed,
        "relaxed": relaxed,
        "largest_width": float(np.max(high - low)),
    }
