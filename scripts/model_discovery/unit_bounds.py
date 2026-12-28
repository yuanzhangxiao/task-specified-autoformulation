"""Sharp all-event error for a coordinate interpreted up to one change of units.

The observation gain is positive, unknown and constant across events. Unknown
magnitudes, negative coordinates and nonattainment at zero all matter.
See docs/PHASE_C_PHYSICAL_UNITS.md.
"""

from __future__ import annotations

from fractions import Fraction
from sys import float_info
from typing import NamedTuple

import numpy as np


class Line(NamedTuple):
    slope: int
    offset: int
    sample: int


def _integer_columns(x: np.ndarray) -> tuple[int, list[list[int]]]:
    """Use one exact power-of-two denominator for all lines."""
    ratios = [[float(v).as_integer_ratio() for v in row] for row in x]
    unit = max(d for row in ratios for _, d in row)
    return unit, [[n * (unit // d) for n, d in row] for row in ratios]


def _minimum(lines: list[Line]) -> tuple[Fraction, list[Line]]:
    """Locate a minimum over nonnegative gains and its supporting lines."""
    hull: list[Line] = []
    cuts: list[Fraction] = []
    for line in sorted(lines, key=lambda x: (x.slope, -x.offset)):
        if hull and hull[-1].slope == line.slope:
            continue
        while hull:
            prev = hull[-1]
            meet = Fraction(prev.offset - line.offset, line.slope - prev.slope)
            if not cuts or meet > cuts[-1]:
                cuts.append(meet)
                break
            hull.pop()
            cuts.pop()
        hull.append(line)
    for i, line in enumerate(hull):
        if line.slope < 0 or (i < len(cuts) and cuts[i] <= 0):
            continue
        if not line.slope or not i or cuts[i - 1] <= 0:
            return Fraction(line.offset), [line]
        return line.offset + line.slope * cuts[i - 1], [hull[i - 1], line]
    raise ArithmeticError("Expected a lower bound of zero")


def _interval(lines: list[Line], allowance: Fraction) -> dict | None:
    """Intersect the feasible half-lines with the open positive axis."""
    lower, upper = Fraction(0), None
    for slope, b, _ in lines:
        if not slope:
            if b > allowance:
                return None
            continue
        boundary = (allowance - b) / slope
        if slope < 0:
            lower = max(lower, boundary)
        elif upper is None or boundary < upper:
            upper = boundary
        if upper is not None and (upper <= 0 or lower > upper):
            return None
    return {
        "lower": str(lower),
        "open_lower": lower == 0,
        "upper": str(upper) if upper is not None else None,
    }


def _represent(x: Fraction):
    """Keep an exact fraction alongside any display number in float range."""
    try:
        value = float(x)
    except OverflowError:
        value = None
    return {"exact": str(x), "value": None if x and value == 0 else value}


def validate_limit(limit: float) -> None:
    """An absolute tolerance must fit in the range of a finite observation."""
    if type(limit) not in {int, float} or not 0 <= limit <= float_info.max:
        raise ValueError("Need a finite nonnegative allowance")


def _constraints(left, right, observed) -> tuple[int, list[Line], int]:
    x = np.asarray([left, right, observed], dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all() or np.any(x[1] < x[0]):
        raise ValueError("Expected aligned finite readings and ordered intervals")
    unit, (lo, hi, y) = _integer_columns(x)
    lines = [Line(0, 0, -1)]
    for i, (a, b, v) in enumerate(zip(lo, hi, y, strict=True)):
        lines.extend([Line(a, -v, i), Line(-b, v, i)])
    return unit, lines, max(y) - min(y)


def allowed(left, right, observed, limit: float) -> dict | None:
    """Linear-time decision. Return feasible positive gains or None."""
    validate_limit(limit)
    unit, lines, _ = _constraints(left, right, observed)
    return _interval(lines, Fraction(limit) * unit)


def estimate(left, right, observed, limit: float | None = None) -> dict:
    """Find the infimum and test a scientist's optional absolute error bound."""
    if limit is not None:
        validate_limit(limit)
    unit, lines, spread = _constraints(left, right, observed)
    best, active = _minimum(lines)
    interval = _interval(lines, best)
    result = {
        "informative": bool(spread),
        "error": _represent(best / unit),
        "fraction_of_range": _represent(best / spread) if spread else None,
        "attained": interval is not None,
        "gain_at_floor": interval,
        "witness": [
            {
                "index": v.sample,
                "slope": str(Fraction(v.slope, unit)),
                "offset": str(Fraction(v.offset, unit)),
            }
            for v in active
        ],
    }
    if limit is not None:
        allowed = Fraction(limit) * unit
        feasible = _interval(lines, allowed)
        if (feasible is not None) != (
            best < allowed or (best == allowed and interval is not None)
        ):
            raise ArithmeticError("Budget and infimum disagree")
        result["query"] = {
            "limit": limit,
            "possible": feasible is not None,
            "gain": feasible,
        }
    return result
