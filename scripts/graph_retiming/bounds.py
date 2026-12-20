"""Bracket the smallest post-start NMSE under a common monotone time warp."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Bound:
    """The upper endpoint has a continuous witness at the sample knots."""

    lower: float
    upper: float
    unaltered: float
    clock: tuple[float, ...]
    cells: int


def _sum(x):
    return np.einsum("ij,ij->i", x, x)


def _costs(event, p, g, y, start, end, lo, hi):
    """Distances to the restricted segments and to their first points."""
    left = p[start:end].copy()
    right = p[start + 1 : end + 1].copy()
    # Only the first and last cell can extend outside the corridor.
    if g[start] < lo:
        t = (lo - g[start]) / (g[start + 1] - g[start])
        left[0] += t * (p[start + 1] - p[start])
    if g[end] > hi:
        t = (g[end] - hi) / (g[end] - g[end - 1])
        right[-1] += t * (p[end - 1] - p[end])
    residual = y[event] - left
    tangent = right - left
    dot = np.einsum("ij,ij->i", residual, tangent)
    span = _sum(tangent)
    r = np.divide(dot, span, where=span > 0, out=np.zeros_like(span))
    return _sum(residual - np.clip(r, 0, 1)[:, None] * tangent), _sum(residual)


def _positions(t, g, width):
    low, high = np.maximum(t[0], t - width), np.minimum(t[-1], t + width)
    first = np.maximum(0, np.searchsorted(g, low, side="left") - 1)
    end = np.minimum(len(g) - 1, np.searchsorted(g, high, side="right"))
    return low, high, first, end


def _grid(t, p, depth):
    count = 2**depth
    if count == 1:
        return t, p
    a = np.arange(count) / count
    g = np.concatenate([(t[:-1, None] + np.diff(t)[:, None] * a).ravel(), t[-1:]])
    if (np.diff(g) <= 0).any():
        raise ValueError("Grid too fine for these times")
    return g, np.column_stack([np.interp(g, t, c) for c in p.T])


def _matrix(data, columns, length):
    a = np.array([data[k] for k in columns], float).T
    if a.shape != (length, len(columns)) or not np.isfinite(a).all():
        raise ValueError("Need aligned finite trajectories")
    return a


def bracket(
    time, observed, predicted, scales, *, width: float, depth: int = 0
) -> Bound:
    """Evaluate two ordered-cell shortest paths in the specified time units."""
    t = np.asarray(time, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or (np.diff(t) <= 0).any()
        or not isfinite(width)
        or width < 0
    ):
        raise ValueError("Invalid time axis or tolerance")
    if type(depth) is not int or not 0 <= depth <= 16:
        raise ValueError("Unsupported subdivision")
    if (
        not scales
        or observed.keys() != scales.keys()
        or predicted.keys() != scales.keys()
    ):
        raise ValueError("Unmatched outputs")
    keys = sorted(scales)
    scale = np.array([scales[k] for k in keys], float)
    if not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("Need positive finite scales")
    a = _matrix(observed, keys, len(t))
    b = _matrix(predicted, keys, len(t))
    # Remove common offsets before division, including for very large levels.
    y, p = (a - a[0]) / scale, (b - a[0]) / scale
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Overflow in scaled levels")
    norm = y[1:].size
    plain = float(_sum(y[1:] - p[1:]).sum() / norm)
    if not isfinite(plain):
        raise ValueError("Nonfinite loss")
    if width == 0 or len(t) == 2 or plain == 0:
        return Bound(plain, plain, plain, tuple(t.tolist()), 0)
    g, q = _grid(t, p, depth)
    low, high, first, end = _positions(t, g, width)
    lower = upper = np.zeros(1)
    offset = 0
    links = []
    visits = 0
    for i in range(1, len(t) - 1):
        j, k = first[i], end[i]
        visits += int(k - j)
        ca, cb = _costs(i, q, g, y, j, k, low[i], high[i])
        ix = np.minimum(np.arange(j - offset, k - offset), len(upper) - 1)
        # Prefix minima are computed over precisely the preceding row.
        sums = np.minimum.accumulate(upper)
        prev = np.maximum.accumulate(np.where(upper == sums, np.arange(len(upper)), 0))
        links.append(prev[ix])
        upper = cb + sums[ix]
        lower = ca + np.minimum.accumulate(lower)[ix]
        offset = j
    final = float((y[-1] - p[-1]) @ (y[-1] - p[-1]))
    lo = float((lower.min() + final) / norm)
    hi = float((upper.min() + final) / norm)
    s = t.copy()
    if hi < plain:
        j = int(upper.argmin())
        for i in range(len(t) - 2, 0, -1):
            s[i] = max(low[i], g[first[i] + j])
            j = links[i - 1][j]
    else:
        hi = plain
    aligned = np.column_stack([np.interp(s, t, c) for c in p.T])
    actual = float(np.sum((aligned[1:] - y[1:]) ** 2) / norm)
    eps = 2e-10 * (1 + plain)
    if (
        not isfinite(actual)
        or not isfinite(lo)
        or not isfinite(hi)
        or lo > hi + eps
        or abs(actual - hi) > eps
        or np.any(s < low)
        or np.any(s > high)
        or (np.diff(s) < 0).any()
    ):
        raise ArithmeticError("Invalid time-change bracket or witness")
    return Bound(min(lo, hi), hi, plain, tuple(s.tolist()), visits)
