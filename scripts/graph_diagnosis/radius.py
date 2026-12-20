"""Computable minimax uncertainty from incomplete coverage of input histories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from scripts.orion_feedback.data import Event

from . import support

LEVELS = (1.0, 4.0, 8.0)
MAX_POINTS = 1_500_000


@dataclass(frozen=True)
class Net:
    """One feature-space sample per time cell, with a continuous coverage radius."""

    points: np.ndarray
    starts: np.ndarray
    dt: np.ndarray
    remainder: np.ndarray
    radii: np.ndarray


def net(t: np.ndarray, u: np.ndarray, delta: float) -> Net:
    """Interpolate commands first. A relaxation's derivative is monotone per ramp."""
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Expected a positive net radius")
    knots, rates = support._values(t, u)
    rates = rates[1:-1]
    memory = knots[:, 1:-1]
    h = np.diff(t)
    slope = np.diff(u) / h
    at_left = (u[:-1, None] - memory[:-1]) * rates
    cap = np.maximum(np.abs(slope), np.max(abs(at_left), axis=1))
    count = np.maximum(1.0, np.ceil((cap * h) / (2 * delta)))
    if not np.isfinite(count).all() or count.sum() > MAX_POINTS:
        raise ValueError("Refine fewer controls or use a coarser mesh")
    count = count.astype(int)
    starts = np.r_[0, np.cumsum(count)[:-1]]
    ix = np.repeat(np.arange(len(count)), count)
    offset = np.arange(len(ix)) - starts[ix]
    dt = h[ix] / count[ix]
    lag = (offset + 0.5) * dt
    destination = u[ix] + lag * slope[ix]
    z = lag[:, None] * rates
    # Integrate each partial ramp from the known original left endpoint.
    m = (
        memory[ix] * np.exp(-z)
        - u[ix, None] * np.expm1(-z)
        + (lag * slope[ix])[:, None] * support._ramp(z)
    )
    return Net(
        np.column_stack([destination, m]),
        starts,
        dt,
        (count[ix] - offset - 1) * dt,
        cap[ix] * (dt / 2),
    )


def filtered(n: Net, forcing: np.ndarray, rate: float) -> np.ndarray:
    """Exact stable response at every original post-start knot for stepwise input."""
    if (
        forcing.shape[0] != len(n.dt)
        or forcing.ndim != 2
        or not np.isfinite(forcing).all()
        or not np.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError("Invalid response dimensions or rate")
    weights = -np.expm1(-rate * n.dt) * np.exp(-rate * n.remainder)
    change = np.add.reduceat(weights[:, None] * forcing, n.starts, axis=0)
    decay = np.exp(-rate * np.add.reduceat(n.dt, n.starts))
    for i in range(1, len(change)):
        change[i] += decay[i] * change[i - 1]
    return change


def bands(
    profile: Net,
    dist: np.ndarray,
    training_radius: float,
    levels: tuple[float, ...] = LEVELS,
    rate: float = support.RESPONSE_RATE,
) -> dict:
    """Lower and upper envelopes of an attainable worst-case mean squared effect."""
    if (
        dist.shape != profile.dt.shape
        or not np.isfinite(dist).all()
        or np.any(dist < 0)
        or not np.isfinite(training_radius)
        or training_radius < 0
        or not levels
        or any(s <= 0 for s in levels)
        or not np.isfinite(levels).all()
    ):
        raise ValueError("Invalid distances or effect class")
    lower = np.maximum(0.0, dist - profile.radii - training_radius - support.GUARD)
    upper = dist + profile.radii + support.GUARD
    scale = np.array(levels)
    lo = filtered(profile, np.minimum(lower[:, None] * scale, 1.0), rate)
    hi = filtered(profile, np.minimum(upper[:, None] * scale, 1.0), rate)
    return {
        str(float(level)): {
            "low": float((lo[:, i] ** 2).mean()),
            "high": min(1.0, float((hi[:, i] ** 2).mean())),
        }
        for i, level in enumerate(scale)
    }


class Coverage:
    """A training input set. No target observations enter the distance calculation."""

    def __init__(self, data: list[Event], delta: float):
        if not data:
            raise ValueError("No training schedules")
        self.duration = float(np.median([e.t[-1] - e.t[0] for e in data]))
        self.origin = float(np.median([e.u[0] for e in data]))
        self.scale = max(float(np.max(abs(e.u - self.origin))) for e in data)
        if not self.duration > 0 or not self.scale > 0:
            raise ValueError("Degenerate time or input scale")
        self.known = [(e.t - e.t[0], e.u.copy()) for e in data]
        self.delta = delta
        prepared = [self.mesh(e) for e in data]
        if sum(len(m.dt) for m in prepared) > MAX_POINTS:
            raise ValueError("Command set too large for this net")
        self.radius = max(float(m.radii.max()) for m in prepared)
        self.tree = cKDTree(np.vstack([m.points for m in prepared]))

    def mesh(self, e: Event) -> Net:
        return net(
            (e.t - e.t[0]) / self.duration, (e.u - self.origin) / self.scale, self.delta
        )

    def evaluate(self, e: Event) -> dict:
        probe = self.mesh(e)
        if any(
            np.array_equal(e.t - e.t[0], t) and np.array_equal(e.u, u)
            for t, u in self.known
        ):
            return {str(level): {"low": 0.0, "high": 0.0} for level in LEVELS}
        distance = self.tree.query(probe.points, k=1, p=np.inf)[0]
        return bands(probe, distance, self.radius)
