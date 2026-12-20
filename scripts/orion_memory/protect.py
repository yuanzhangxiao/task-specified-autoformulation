"""Fitting-set waveform and first-response protections, relative to one fixed parent."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from scripts.orion_cycles import oscillator as base
from scripts.orion_cycles.shoot import Shooting as Original
from scripts.orion_feedback.data import Event
from scripts.orion_stability.search import Judge as StressRule

from . import dynamics
from .screen import blocks
from .shoot import Shooting


def crossing(t, delta):
    """First signed contrast over a tenth of a fitting SD, in horizon units."""
    hits = np.flatnonzero(np.abs(delta) >= 0.10)
    if not len(hits):
        return None
    i = int(hits[0])
    sign = int(np.sign(delta[i]))
    at = t[i]
    if i:
        at = t[i - 1] + (t[i] - t[i - 1]) * (sign * 0.10 - delta[i - 1]) / (
            delta[i] - delta[i - 1]
        )
    return sign, float((at - t[0]) / (t[-1] - t[0]))


def pairs(events):
    """Same grid, measured start and initial input. Require a distinct stimulus."""
    for i, j in combinations(range(len(events)), 2):
        a, b = events[i], events[j]
        if (
            a.u[0] != b.u[0]
            or a.y[0] != b.y[0]
            or not np.array_equal(a.t, b.t)
            or np.array_equal(a.u, b.u)
        ):
            continue
        obs = crossing(a.t, a.y - b.y)
        if obs is not None:
            yield (i, j, *obs)


class Guard:
    """Protect every low-error event and timely, correct paired response on training."""

    def __init__(self, events, parent_y):
        self.events = events
        self.slices = blocks(events)
        self.y = np.concatenate([e.y[1:] for e in events])
        self.old = self.losses(parent_y)
        self.good = self.old <= 0.10
        self.limit = np.where(self.good, 1.25 * self.old + 0.01, np.inf)
        self.constraints = []
        for i, j, direction, time in pairs(events):
            x = self.detect(i, j, parent_y)
            if x is not None and direction == x[0] and abs(time - x[1]) <= 0.05:
                self.constraints.append(
                    (i, j, direction, time, abs(time - x[1]) + 0.025)
                )

    def losses(self, y):
        return np.array([float(np.mean((y[s] - self.y[s]) ** 2)) for s in self.slices])

    def detect(self, i, j, y):
        return crossing(
            self.events[i].t, np.r_[0.0, y[self.slices[i]] - y[self.slices[j]]]
        )

    def check(self, y):
        losses = self.losses(y)
        late = []
        for i, j, direction, time, limit in self.constraints:
            x = self.detect(i, j, y)
            if x is None or x[0] != direction or abs(x[1] - time) > limit:
                late.append([i, j])
        bad = np.flatnonzero(losses > self.limit).tolist()
        return {
            "events": losses.tolist(),
            "regressions": bad,
            "lost_pairs": late,
            "passed": not (bad or late),
        }

    def penalty(self, err, jac):
        # A soft margin starts inside each hard envelope. Screen again after fitting.
        extra = np.zeros(len(self.slices))
        derivative = np.zeros((len(extra), jac.shape[1]))
        scale = 3.0 / np.sqrt(len(extra))
        for i in np.flatnonzero(self.good):
            s = self.slices[i]
            rms = np.sqrt(np.mean(err[s] ** 2))
            cap = np.sqrt(1.15 * self.old[i] + 0.006)
            if rms > cap:
                extra[i] = scale * (rms - cap)
                derivative[i] = scale * (err[s] @ jac[s]) / (len(err[s]) * rms)
        return extra, derivative


def simulation(events, edge, factor):
    return Original(events, factor) if edge is None else Shooting(events, edge, factor)


def probes(events):
    t = np.linspace(
        0.0,
        float(np.median([e.t[-1] for e in events])),
        int(np.median([len(e.t) for e in events])),
    )
    start = np.full_like(t, np.median([e.y[0] for e in events]))
    return [
        Event(e.t, scale * e.u, e.y) for scale in (0.975, 1.025) for e in events
    ] + [Event(t, np.full_like(t, level), start) for level in (-1.0, 1.0)]


class Review(StressRule):
    """Keep the parent's risk functional and test each selected curve on finer grids."""

    def __init__(self, events, edge):
        self.edge = edge
        self.events = events
        self.sim = simulation(events, edge, 2)
        self.probes = simulation(probes(events), edge, 2)
        self.width = len(self.sim.y)
        self.bounds = (
            min(float(e.y.min()) for e in events) - 0.5,
            max(float(e.y.max()) for e in events) + 0.5,
        )

    def certify(self, point, guard):
        p = np.array(point)
        y = self.sim.evaluate(p)[0]
        # Replay without changing estimated coefficients or reading later outcomes.
        fn = (
            base.checked
            if self.edge is None
            else lambda e, z: dynamics.checked(e, z, self.edge)
        )
        curves = [fn(e, p) for e in self.events]
        high = np.concatenate([z[0][1:] for z in curves])
        gap = float(np.max(abs(high - y)))
        if gap > 1.0e-3:
            raise ValueError("Fitting grid disagrees with refined trajectory")

        def effect(z):
            return float(np.linalg.norm((y - z) * self.sim.w))

        effects = {}
        for name, i, scale in (
            ("memory", 0, 0.0),
            ("excess_gain", 4, 0.95),
            ("restoring", 5, 0.95),
            ("production", 13, 0.95),
        ):
            q = p.copy()
            q[i] *= scale
            effects[name] = effect(self.sim.evaluate(q)[0])
        if self.edge:
            effects["new_edge"] = effect(Original(self.events, 2).evaluate(p[:-2])[0])
        cut = [
            base.replay(e, point, 2, cut=True)[1:]
            if self.edge is None
            else dynamics.replay(e, point, self.edge, 2, cut=True)[1:, -1]
            for e in self.events
        ]
        effects["memory_to_loop"] = effect(np.concatenate(cut))
        idle = [Event(e.t, e.u * 0.0, e.y) for e in self.events]
        effects["command"] = effect(simulation(idle, self.edge, 2).evaluate(p)[0])
        if min(effects.values()) <= 1.0e-5:
            raise ValueError("No resolved fitting effect for a required pathway")
        return {
            "effects": effects,
            "grid_gap": gap,
            "fine_gap": max(z[1] for z in curves),
            "training_nmse": float(np.sum(((high - self.sim.y) * self.sim.w) ** 2)),
            "protection": guard.check(high),
        }
