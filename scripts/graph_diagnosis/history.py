"""Lower bounds for low-degree causal input-output maps on shared time grids.

No assumptions on the number of hidden states for a linear realization.
Use integer subspaces on exactly the recorded binary numbers. The degree refers
to the input-output map, not the degree of a nonlinear differential equation.
"""

from __future__ import annotations

import math
from fractions import Fraction as Q

import numpy as np

from scripts.orion_feedback.data import Event

Column = tuple[int, ...]
MAX_EVENTS = 40
MAX_DEGREE = 4


def _dyadic(values) -> tuple[Column, int]:
    """Represent a vector of finite binary64 values with a shared denominator."""
    ratios = [float(v).as_integer_ratio() for v in values]
    scale = max(d for _, d in ratios)
    return tuple(a * (scale // d) for a, d in ratios), scale


def _inner(a: Column, b: Column) -> int:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _append(span: list[Column], z: Column) -> bool:
    """Integer Gram-Schmidt with zero residual determined by exact arithmetic."""
    if len(span) == len(z):
        return False
    for b in span:
        dot = _inner(z, b)
        if dot:
            norm = _inner(b, b)
            z = tuple(a * norm - x * dot for a, x in zip(z, b, strict=True))
            common = math.gcd(*z)
            if not common:
                return False
            z = tuple(k // common for k in z)
    if not any(z):
        return False
    span.append(z)
    return True


def _spaces(linear: list[Column], depth: int) -> list[list[Column]]:
    """Products with a linear basis generate all monomials through each degree."""
    spaces = [linear.copy()]
    for _ in range(1, depth):
        prior = spaces[-1]
        following = prior.copy()
        for col in linear[1:]:
            if len(following) == len(col):
                break
            for v in prior[1:]:
                if len(following) == len(col):
                    break
                _append(following, tuple(a * b for a, b in zip(col, v, strict=True)))
        spaces.append(following)
    return spaces


def _residual(space: list[Column], value: Column, scale: int) -> Q:
    if len(value) == len(space):
        return Q()
    total = Q(_inner(value, value))
    for z in space:
        total -= Q(_inner(value, z) ** 2, _inner(z, z))
    return total / scale**2


def _floor_float(x: Q) -> float:
    """Round the nonnegative exact lower bound down for display."""
    a = float(x)
    return math.nextafter(a, 0.0) if Q(a) > x else a


def history_bound(data: list[Event], depth: int = 3) -> dict:
    """Lower bound mean whole-event error, excluding the initial observation.

    This exact small-panel diagnostic requires a common grid. Every prefix
    includes the starting output and the complete supplied input up to that
    knot. A new, unrestricted polynomial may be chosen at *each* output knot.
    """
    n = len(data)
    if not (2 <= n <= MAX_EVENTS and 1 <= depth <= MAX_DEGREE):
        raise ValueError("Unsupported number of events or polynomial degree")
    grid = data[0].t
    if (
        grid.ndim != 1
        or len(grid) < 2
        or not np.all(np.isfinite(grid))
        or not np.all(np.diff(grid) > 0)
        or any(
            not np.array_equal(e.t, grid)
            or e.u.shape != grid.shape
            or e.y.shape != grid.shape
            or not np.all(np.isfinite(e.u))
            or not np.all(np.isfinite(e.y))
            for e in data
        )
    ):
        raise ValueError("Need finite aligned data with the same increasing grid")
    linear = [(1,) * n]
    y = np.array([e.y for e in data]).T
    u = np.array([e.u for e in data]).T
    _append(linear, _dyadic(y[0])[0])
    _append(linear, _dyadic(u[0])[0])
    spaces = _spaces(linear, depth)
    squares, total = Q(), Q()
    errors = [Q() for _ in spaces]
    ranks = []
    worst = [(Q(), None) for _ in spaces]
    for i, (target, command) in enumerate(zip(y, u, strict=True)):
        values, den = _dyadic(target)
        squares += Q(_inner(values, values), den**2)
        total += Q(sum(values), den)
        if not i:
            continue
        if _append(linear, _dyadic(command)[0]):
            spaces = _spaces(linear, depth)
        now = [len(s) for s in spaces]
        if not ranks or now != ranks[-1]["ranks"]:
            ranks.append({"first_knot": i, "ranks": now})
        for d, space in enumerate(spaces):
            part = _residual(space, values, den)
            errors[d] += part
            if part > worst[d][0]:
                worst[d] = (part, i)
    variance = (squares - total**2 / y.size) / y.size
    count = n * (len(grid) - 1)
    return {
        "events": n,
        "knots": len(grid),
        "rank_changes": ranks,
        "variance": float(variance),
        "bounds": [
            {
                "degree": d + 1,
                "mse": _floor_float(loss / count),
                "nmse": _floor_float(loss / count / variance) if variance else None,
                "nonzero": bool(loss),
                "peak_residual_knot": worst[d][1],
                "max_error_minimum": math.nextafter(
                    math.sqrt(_floor_float(worst[d][0] / n)), 0.0
                ),
            }
            for d, loss in enumerate(errors)
        ],
    }
