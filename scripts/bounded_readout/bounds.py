"""Identified quantities for y' = source - d y with bounded source.

The relaxed forcing is arbitrary within its bounds on each interval. The
initial observation is used exactly. Nothing in this module depends on the
hidden dynamics or the names of states, commands or benchmarks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def series(t, y):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        t.ndim != 1
        or y.shape != t.shape
        or len(t) < 2
        or not np.all(np.isfinite([t, y]))
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError(
            "Aligned finite observations on a strictly increasing grid required"
        )
    return t, y


def transition(dt, d):
    """Homogeneous multiplier and contribution of a unit constant source."""
    if d < 0 or not np.isfinite(d):
        raise ValueError("Expected finite nonnegative leakage")
    h = np.asarray(dt, dtype=float)
    return (np.exp(-d * h), -np.expm1(-d * h) / d) if d else (np.ones_like(h), h)


def rates(t, y, d):
    """Exact weighted mean drive on each *observed* interval at given d."""
    t, y = series(t, y)
    _, g = transition(np.diff(t), d)
    return d * y[:-1] + np.diff(y) / g


def exposure(t, y, d, center, amp, *, radius=0.0):
    """A lower bound on the required widening in source units with fixed center.

    With positive radius, nonadjacent intervals can be the most restrictive.
    Only the zero-radius case can use just the adjacent intervals.
    """
    t, y = series(t, y)
    if min(amp, radius) < 0 or not np.isfinite([center, amp, radius]).all():
        raise ValueError("Invalid amplitude, center or observation tolerance")
    if radius == 0:
        return max(0.0, float(np.max(abs(rates(t, y, d) - center))) - amp)
    result = 0.0
    for j in range(1, len(y)):
        m, g = transition(t[j] - t[:j], d)
        allow = radius * (1.0 + m * (np.arange(j) > 0))
        out = abs(y[j] - m * y[:j] - center * g)
        result = max(result, float(np.max((out - allow) / g)) - amp)
    return result


@dataclass(frozen=True)
class Witness:
    """Two measurements certifying the unavoidable worst absolute error."""

    radius: float
    left: int
    right: int
    direction: str

    def public(self):
        return asdict(self)


def bound(t, y, d, center, amp) -> Witness:
    """Exact L-infinity distance to the bounded-input relaxation, fixed y[0]."""
    t, y = series(t, y)
    if not np.isfinite([center, amp]).all() or amp < 0:
        raise ValueError("Expected finite center and nonnegative amplitude")
    best = Witness(0.0, 0, 1, "within_envelope")
    initial = np.ones(len(t))
    initial[0] = 0.0
    # O(n^2) work, O(n) storage. No discrete derivative is required.
    for j in range(1, len(t)):
        a, g = transition(t[j] - t[:j], d)
        gap = y[j] - a * y[:j] - center * g
        needed = (abs(gap) - amp * g) / (1.0 + initial[:j] * a)
        i = int(np.argmax(needed))
        if needed[i] > best.radius:
            best = Witness(
                float(needed[i]), i, j, "too_high" if gap[i] > 0 else "too_low"
            )
    return best


def recover(t, y, d, center, amp, radius):
    """Exhibit a compatible curve and interval drives, or return None."""
    t, y = series(t, y)
    if not np.isfinite([center, amp, radius]).all() or min(amp, radius) < 0:
        raise ValueError("Invalid parameters")
    a, g = transition(np.diff(t), d)
    low, high = y - radius, y + radius
    low[0] = high[0] = y[0]
    # Round-off guard for intervals that are analytically tangent.
    tol = 64 * np.finfo(float).eps * (1.0 + max(abs(y)) + radius)
    for j, (mult, gain) in enumerate(zip(a, g, strict=True), 1):
        low[j] = max(low[j], mult * low[j - 1] + gain * (center - amp))
        high[j] = min(high[j], mult * high[j - 1] + gain * (center + amp))
        if high[j] + tol < low[j]:
            return None
    x = np.empty_like(y)
    x[-1] = np.clip(y[-1], low[-1], high[-1])
    for i in range(len(y) - 2, -1, -1):
        # The closest predecessor to the drive center, clamped to its
        # reachable interval, realizes a permitted input.
        if a[i] > np.finfo(float).tiny:
            aim = (x[i + 1] - center * g[i]) / a[i]
            x[i] = min(max(aim, low[i]), high[i])
        else:
            x[i] = (low[i] + high[i]) * 0.5
    return x, rates(t, x, d)


def describe(data, d, center, amp):
    """Summarize an entire fitting complement, using actual event clocks."""
    rows = []
    for i, e in enumerate(data):
        w = bound(e.t, e.y, d, center, amp)
        err = w.radius
        near = recover(e.t, e.y, d, center, amp, err)
        if near is None:
            raise ArithmeticError("Inconsistent reachability")
        values = rates(e.t, e.y, d)
        x, u = near
        gap = np.max(abs(u - center)) - amp
        rows.append(
            {
                "index": i,
                **w.public(),
                "t0": float(e.t[w.left]),
                "t1": float(e.t[w.right]),
                "max_correction": float(np.max(abs(e.y - x))),
                "drive_roundoff": max(0.0, float(gap)),
                "drive_min": float(values.min()),
                "drive_max": float(values.max()),
                "outside": int((abs(values - center) > amp + 1.0e-12).sum()),
                "count": len(values),
            }
        )
    return {
        "rows": rows,
        "max_error_bound": max(r["radius"] for r in rows),
        "outside_fraction": sum(r["outside"] for r in rows)
        / sum(r["count"] for r in rows),
        "source_min": min(r["drive_min"] for r in rows),
        "source_max": max(r["drive_max"] for r in rows),
    }
