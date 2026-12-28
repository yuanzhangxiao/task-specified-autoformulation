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


def _report(gap: int, unit: int, spread: int, *, exact: bool = False) -> dict:
    """Avoid printing zero when a strictly positive rational underflows."""
    loss = Fraction(gap, 2 * unit)
    values = {"error": float(loss), "fraction_of_range": None}
    if exact:
        values["exact_error"] = str(loss)
    if gap and not values["error"]:
        values.update(error=None, exact_error=str(loss))
    if spread:
        fraction = Fraction(gap, 2 * spread)
        values["fraction_of_range"] = float(fraction)
        if gap and not values["fraction_of_range"]:
            values.update(fraction_of_range=None, exact_fraction_of_range=str(fraction))
    return values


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
        cost[label] = gap
        directions[label] = {
            **_report(gap, unit, spread, exact=True),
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
        **_report(best, unit, spread),
        "exact_link_excluded": bool(best),
        "directions": directions,
    }


def sensitivity(original, refined, sensor) -> dict:
    """Allow one extra mesh difference and a floating point allowance."""
    a, b = (np.asarray(v, dtype=float) for v in (original, refined))
    if a.shape != b.shape or not a.size or a.ndim != 1:
        raise ValueError("Mismatched trajectories")
    if not np.isfinite([a, b]).all():
        raise ValueError("Need finite coordinates")
    scale = float(np.max(np.abs([a, b])))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        padding = np.abs(a - b) + 128 * np.finfo(float).eps * scale
        low = np.nextafter(np.minimum(a, b) - padding, -np.inf)
        high = np.nextafter(np.maximum(a, b) + padding, np.inf)
        width = float(np.max(high - low))
    if not np.isfinite([low, high]).all():
        raise ValueError("Need finite uncertainty interval endpoints")
    fixed = radius(a, a, sensor)
    relaxed = radius(low, high, sensor)
    for k, d in fixed["directions"].items():
        if Fraction(relaxed["directions"][k]["exact_error"]) > Fraction(
            d["exact_error"]
        ):
            raise ValueError("Relaxation cannot increase the violation")
    result = {"fixed": fixed, "relaxed": relaxed, "largest_width": width}
    if not np.isfinite(width):
        result.update(largest_width=None, width_status="outside_float_range")
    return result
