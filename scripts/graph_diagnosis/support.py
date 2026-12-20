"""An input-only test for possible unseen responses via causal memories.

Each candidate feature is a raw command, a first-order filter, or a
difference of two of them. Profiles on the *entire* training intervals
fix a box before any new command. Out-of-box responses are a possibility,
not an assertion about the unknown data generator.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from scripts.orion_feedback.data import Event

RATES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
WIDTH = 1 / 8
RESPONSE_RATE = 16.0
GUARD = 1e-10


def _ramp(h: np.ndarray) -> np.ndarray:
    """Mean fraction of a linear change followed by a unit relaxation."""
    small = h < 1e-4
    v = h.copy()
    v[small] = h[small] * (
        0.5 + h[small] * (-1 / 6 + h[small] * (1 / 24 - h[small] / 120))
    )
    v[~small] = 1 + np.expm1(-h[~small]) / h[~small]
    return v


def _values(t: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (
        t.ndim != 1
        or len(t) < 2
        or t.shape != u.shape
        or not (
            np.all(np.isfinite(t)) and np.all(np.diff(t) > 0) and np.all(np.isfinite(u))
        )
    ):
        raise ValueError("Use one finite input on an increasing grid")
    rates = np.array(RATES)
    h = np.diff(t)[:, None] * rates
    old = np.exp(-h)
    increment = u[:-1, None] * (-np.expm1(-h)) + np.diff(u)[:, None] * _ramp(h)
    z = np.zeros((len(t), len(rates) + 2))
    z[:, 0] = u
    for i, (a, b) in enumerate(zip(old, increment, strict=True)):
        z[i + 1, 1:-1] = a * z[i, 1:-1] + b
    return z, np.r_[0.0, rates, 0.0]


def _value_at(start, u, k, dt, slope):
    h = k * dt
    return start + (u - start) * (-np.expm1(-h)) + slope * dt * _ramp(h)


def features() -> list[tuple[int, int]]:
    """Shorter time constant first. Last channel is a constant zero."""
    return list(combinations(range(len(RATES) + 2), 2))


def labels() -> list[str]:
    channels = ["u", *[f"filter_{k:g}" for k in RATES], "0"]
    return [
        channels[i] if j == len(channels) - 1 else channels[i] + " - " + channels[j]
        for i, j in features()
    ]


def extrema(t: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interval extrema at endpoints and any root of a two-exponential derivative."""
    z, rates = _values(t, u)
    i, j = np.array(features()).T
    vals = z[:, i] - z[:, j]
    low = np.minimum(vals[:-1], vals[1:])
    high = np.maximum(vals[:-1], vals[1:])
    dt = np.diff(t)
    slope = np.diff(u) / dt
    # f'(s) = slope + A exp(-k s). The first and last channels
    # are u (A=0) and zero (k=0, A=-slope).
    amp = (u[:-1, None] - z[:-1]) * rates - slope[:, None]
    amp[:, 0] = 0.0
    a, b = amp[:, i], amp[:, j]
    knot, slot = np.where(
        ((a > 0) & (b > 0) | (a < 0) & (b < 0)) & (rates[i] != rates[j])
    )
    root = (np.log(np.abs(a[knot, slot])) - np.log(np.abs(b[knot, slot]))) / (
        rates[i[slot]] - rates[j[slot]]
    )
    keep = (root > 0) & (root < dt[knot])
    knot, slot, root = knot[keep], slot[keep], root[keep]

    def at(indices):
        col = indices[slot]
        return _value_at(z[knot, col], u[knot], rates[col], root, slope[knot])

    edge = at(i) - at(j)
    low[knot, slot] = np.minimum(low[knot, slot], edge)
    high[knot, slot] = np.maximum(high[knot, slot], edge)
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError("Nonfinite support")
    return low, high


def fit(data: list[Event]) -> dict:
    """Use raw fitting schedules, never responses, to predefine the family."""
    if not data:
        raise ValueError("No fitting inputs")
    duration = float(np.median([e.t[-1] - e.t[0] for e in data]))
    center = float(np.median([e.u[0] for e in data]))
    scale = max(float(np.abs(e.u - center).max()) for e in data)
    if not duration > 0 or not scale > 0:
        raise ValueError("Require a nonconstant input design")
    bounds = []
    for e in data:
        lo, hi = extrema((e.t - e.t[0]) / duration, (e.u - center) / scale)
        bounds.append((lo.min(axis=0), hi.max(axis=0)))
    lo = np.min([a for a, _ in bounds], axis=0) - GUARD
    hi = np.max([a for _, a in bounds], axis=0) + GUARD
    return {
        "duration": duration,
        "center": center,
        "scale": scale,
        "labels": labels(),
        "low": lo.tolist(),
        "high": hi.tolist(),
    }


def _response(dt, excess):
    """A lower envelope for a stable, unit-amplitude response to excess."""
    h = RESPONSE_RATE * dt
    a = np.exp(-h)
    x = np.maximum(excess, 0.0) / WIDTH
    force = (1 - 1 / (1 + x**2)) * (-np.expm1(-h[:, None]))
    acc = np.zeros(x.shape[1])
    total = acc.copy()
    for factor, increment in zip(a, force, strict=True):
        acc = factor * acc + increment
        total += acc**2
    return total / len(h)


def evaluate(plan: dict, t: np.ndarray, u: np.ndarray) -> dict:
    """Return a possible conditional minimax loss in squared training SD."""
    lo, hi = np.array(plan["low"]), np.array(plan["high"])
    if (
        plan["labels"] != labels()
        or lo.shape != hi.shape
        or lo.shape != (len(labels()),)
    ):
        raise ValueError("Mismatched feature plan")
    t = (t - t[0]) / plan["duration"]
    low, high = extrema(t, (u - plan["center"]) / plan["scale"])
    # The smaller excess per complete interval gives a lower bound
    # on the filtered output for either choice of sign of the effect.
    below = _response(np.diff(t), lo - high)
    above = _response(np.diff(t), low - hi)
    excess = np.maximum(lo - low.min(axis=0), high.max(axis=0) - hi)
    choices = []
    for i, key in enumerate(labels()):
        if excess[i] > 0:
            more = (above[i], high[:, i].max() - hi[i]) > (
                below[i],
                lo[i] - low[:, i].min(),
            )
            magnitude = high[:, i].max() - hi[i] if more else lo[i] - low[:, i].min()
            choices.append(
                {
                    "feature": key,
                    "peak_excess": float(magnitude),
                    "side": "high" if more else "low",
                    "lower_nmse": float(max(above[i], below[i])),
                }
            )
    choices.sort(key=lambda d: (-d["lower_nmse"], -d["peak_excess"], d["feature"]))
    return {
        "outside": len(choices),
        "worst": choices[0] if choices else None,
        "lower_nmse": choices[0]["lower_nmse"] if choices else 0.0,
    }
