"""Two-stage response to a changing stimulus, with optional rate modulation.

On dimensionless time s and nonnegative exposure rate v, let
    M' = v,  P' = v - r P,  W' = r(P - W),   r = r0(1 + gamma M).
Each pool starts at zero. The unit pulse response of W is x exp(-x)
where x is elapsed integrated rate since deposition. Hence e W <= M
even when the clock varies. A power of the active fraction can make the
response narrower without a long chain of unobserved compartments.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

EPS = 1.0e-6


def refine(t: np.ndarray, v: np.ndarray, factor: int):
    if factor <= 0 or factor > 64 or not isinstance(factor, int):
        raise ValueError("Invalid grid refinement")
    if factor == 1:
        return t, v

    def up(x):
        a = np.arange(factor) / factor
        y = x[..., :-1, None] + a * np.diff(x)[..., None]
        return np.concatenate([y.reshape(*x.shape[:-1], -1), x[..., -1:]], axis=-1)

    return up(t), up(v)


def stimuli(d: dict, events: list[dict]) -> np.ndarray:
    """Scale with the reference area and duration in fitting units."""
    raw = np.asarray([e["inputs"][d["driver"]] for e in events])
    v = d["sign"] * (raw - d["zero"]) * d["duration"] / d["area"]
    if np.any(v < 0.0) or not np.isfinite(v).all() or np.any(v[:, 0]):
        raise ValueError("Unseen stimulus orientation or different initial level")
    return v


def _prefix(inc):
    return np.concatenate((np.zeros((len(inc), 1)), np.cumsum(inc, axis=1)), axis=1)


def _recurrence(step, source, convert):
    """Reach the two serial pools by solving their bidiagonal recurrences."""
    a = np.exp(-step)
    link = -a.copy()
    link[:, 0] = 0.0
    band = np.array([np.ones(a.size), np.roll(link.ravel(), -1)])
    p = solve_banded((1, 0), band, source.ravel(), check_finite=False).reshape(a.shape)
    conversion = step * a * np.roll(p, 1, axis=1)
    conversion[:, 0] = 0.0
    w = solve_banded((1, 0), band, (convert + conversion).ravel(), check_finite=False)
    return np.column_stack([np.zeros(len(w) // a.shape[1]), w.reshape(a.shape)])


class Exposure:
    """Exact mass and integrated mass for piecewise linear inputs."""

    def __init__(self, t: np.ndarray, v: np.ndarray):
        if (
            t.ndim != 1
            or v.ndim != 2
            or v.shape[1] != t.size
            or len(t) < 2
            or np.any(np.diff(t) <= 0.0)
            or np.any(v < 0.0)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Require aligned nonnegative stimuli")
        h = np.diff(t)
        left, right = v[:, :-1], v[:, 1:]
        self.t = t - t[0]
        self.m = _prefix(h * (left + right) / 2.0)
        self.area = _prefix(h * (self.m[:, :-1] + h * (2.0 * left + right) / 6.0))
        self.active = np.nonzero((left + right) > 0.0)
        # Integrate the deposit in each active interval by Gauss-Legendre,
        # advancing older material exactly in elapsed integrated rate.
        pos, w = np.polynomial.legendre.leggauss(4)
        z = (pos + 1.0) / 2.0
        a, b = left[self.active][:, None], right[self.active][:, None]
        m = self.m[:, :-1][self.active][:, None]
        dt = h[self.active[1]][:, None]
        self.mass = 0.5 * w * dt * ((1.0 - z) * a + z * b)
        self.remaining = dt * (1.0 - z)
        self.under = dt * (
            (1.0 - z) * m
            + dt * ((1.0 - z * z) * a / 2.0 + (1.0 - z**3) * (b - a) / 6.0)
        )

    def wave(self, rate: float, power: float, accel: float = 0.0) -> np.ndarray:
        if (
            rate <= 0.0
            or power < 1.0
            or accel < 0.0
            or not np.isfinite([rate, power, accel]).all()
        ):
            raise ValueError(
                "Expected positive rate, power >= 1 and finite acceleration"
            )
        dt = rate * (self.remaining + accel * self.under)
        weight = self.mass * np.exp(-dt)
        initial = np.zeros_like(self.m[:, 1:])
        converted = np.zeros_like(initial)
        initial[self.active] = np.sum(weight, axis=1)
        converted[self.active] = np.sum(weight * dt, axis=1)
        elapsed = rate * (self.t[None, :] + accel * self.area)
        # Always use the forward recursion. The arithmetic for a prefix
        # must be independent of future exposure and the forecast horizon.
        w = _recurrence(np.diff(elapsed, axis=1), initial, converted)
        active = np.e * np.maximum(w, 0.0)
        return active * ((active + EPS) / (self.m + EPS)) ** (power - 1.0)

    def matrix(self, terms: list[list[float]], gain: bool):
        phi = np.stack([self.wave(*q) for q in terms], axis=-1)
        return np.concatenate((phi, self.m[:, :, None] * phi), axis=-1) if gain else phi
