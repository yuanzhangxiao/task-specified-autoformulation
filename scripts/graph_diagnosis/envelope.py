"""Observable lower bounds from exact midpoints of prescribed trajectories."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations

import numpy as np

from .history import _dyadic, _floor_float


def midpoints(commands: np.ndarray, starts: np.ndarray) -> list[tuple[int, int, int]]:
    """Find exact binary64 schedule triples with identical supplied initial conditions.

    Commands have event as the first axis. All drivers must be included on
    a common time grid. Starts encode all other measured initialization data.
    """
    u, s = np.asarray(commands, dtype=float), np.asarray(starts, dtype=float)
    if (
        u.ndim < 2
        or s.ndim < 1
        or len(u) != len(s)
        or not u.size
        or not s.size
        or not np.isfinite(u).all()
        or not np.isfinite(s).all()
    ):
        raise ValueError("Need aligned finite commands and supplied starts")
    flat, _ = _dyadic(u.ravel())
    width = u.size // len(u)
    rows = [flat[j : j + width] for j in range(0, len(flat), width)]
    by_initial = defaultdict(list)
    doubled = defaultdict(list)
    for i, initial in enumerate(s.reshape(len(u), -1)):
        key = tuple(initial)
        by_initial[key].append(i)
        doubled[key, tuple(2 * z for z in rows[i])].append(i)
    cases = []
    for init, group in by_initial.items():
        for i, j in combinations(group, 2):
            if rows[i] == rows[j]:
                continue
            total = tuple(x + y for x, y in zip(rows[i], rows[j], strict=True))
            cases.extend((i, k, j) for k in doubled.get((init, total), ()))
    return sorted(cases)


def audit(clock, commands, starts, outputs) -> dict:
    """Bound any scalar response lying between its two flanking responses.

    Each knot uses only the strongest triple. Overlapping events are never
    added within a knot. Equal post-start sample and equal event weight.
    This is a training diagnostic on aligned piecewise-linear inputs.
    """
    t, u, y = (np.asarray(a, dtype=float) for a in (clock, commands, outputs))
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or u.ndim < 2
        or u.shape[-1] != len(t)
        or y.shape != (len(u), len(t))
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected aligned observations on an increasing common grid")
    cases = [
        (a, b, c) for a, b, c in midpoints(u, starts) if y[a, 0] == y[b, 0] == y[c, 0]
    ]
    if not cases:
        return {"triples": 0, "observed_violation": None, "witness": None}
    vals, scale = _dyadic(y.ravel())
    width = t.size
    variance = Q(
        len(vals) * sum(z * z for z in vals) - sum(vals) ** 2, (len(vals) * scale) ** 2
    )
    largest, hit, total = 0, None, 0
    violated = set()
    for k in range(1, width):
        best = 0
        now = vals[k::width]
        for i, m, j in cases:
            low, high = sorted((now[i], now[j]))
            gap = max(0, low - now[m], now[m] - high)
            if gap:
                violated.add((i, m, j))
            best = max(best, gap)
            if gap > largest:
                largest = gap
                hit = {
                    "indices": [i, m, j],
                    "sample": k,
                    "time": float(t[k]),
                    "observed": [float(y[z, k]) for z in (i, m, j)],
                    "gap": _floor_float(Q(gap, scale)),
                }
        total += best**2
    mse = Q(total, 2 * scale**2 * len(u) * (width - 1))
    return {
        "triples": len(cases),
        "observed_violation": bool(largest),
        "violating_triples": len(violated),
        "witness": hit,
        "minimum_max_abs": _floor_float(Q(largest, 2 * scale)),
        "minimum_mse": _floor_float(mse),
        "minimum_nmse": _floor_float(mse / variance) if variance else None,
    }
