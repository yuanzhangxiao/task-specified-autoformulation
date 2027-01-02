"""A fixed nonlinear effort per nomination, including constrained square rates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts.feedback_paths import integrate
from scripts.function_revision import field, optimize
from scripts.graph_release import locks
from scripts.information_revision.intervals import Intervals
from scripts.information_revision.waveforms import Responses
from scripts.joint_fitting import recovery
from scripts.process_evidence import loss
from scripts.robust_transfer import models, solver
from scripts.robust_transfer.surgery import Seed

from .offers import CONTROL, Offer, Square, cap, check_flow


def cold(t, raw):
    """Refitting an inherited structure does not reuse its historical coefficients."""
    f = models.build(t.brief, raw, None)
    return [
        Offer(
            CONTROL, Seed(raw, recovery._alternative(f, t.data, j).tolist(), None), 0.0
        )
        for j in (0, 1)
    ]


@dataclass(frozen=True)
class Coordinates:
    """Optimize the square root of a nonnegative contribution when present."""

    x: np.ndarray
    low: np.ndarray
    high: np.ndarray
    block: Square | None

    @classmethod
    def make(cls, t, f, offer):
        lo, hi = field.bounds(f, t.data, False)
        x = np.array(offer.seed.theta, dtype=float)
        if (s := offer.square) is None:
            return cls(x, lo, hi, None)
        root = np.asarray(s.root)
        bound = np.full_like(root, np.sqrt(0.48 * cap(t)))

        def put(a, b):
            return np.r_[a[: s.start], b, a[s.start + s.count :]]

        return cls(put(x, root), put(lo, -bound), put(hi, bound), s)

    def image(self, x):
        if self.block is None:
            return x, None
        s = self.block
        i = s.start
        j = i + len(s.names)
        values, part = s.image(x[i:j])
        transform = np.zeros((len(x) - len(s.names) + s.count, len(x)))
        transform[:i, :i] = np.eye(i)
        transform[i : i + s.count, i:j] = part
        transform[i + s.count :, j:] = np.eye(len(x) - j)
        return np.r_[x[:i], values, x[j:]], transform


class Objective(loss.Fit):
    """Keep level and whole-response error on common training scales."""

    def __init__(self, t, f, run, response):
        super().__init__(t.data, f, run, [], optimize.LIMIT)
        self.response = response
        self.optimality = None
        if response:
            self.size += len(response.scale)

    def residual(self, p, x, jac):
        r, j = super().residual(p, x, jac)
        if self.response is None:
            return r, j
        scale = 0.5 * np.sqrt(self.nyobs)
        res = self.response.apply((x[: self.ny] - self.data.reference) * self.weight)
        mat = self.response.apply(jac[: self.ny] * self.weight[:, :, None])
        return np.r_[r, scale * res], np.vstack((j, scale * mat))

    def fit(self, coords: Coordinates):
        x, lo, hi = coords.x, coords.low, coords.high
        gap = np.minimum(0.1 * (hi - lo), 1.0e-8 * (1.0 + hi - lo))
        for _ in range(7):
            x = np.clip(x, lo + gap, hi - gap)
            self.evaluate(coords.image(x)[0])
            if self.points:
                break
            # Shrinking all rates, including powers, preserves the domain of
            # parameter values. Widths and starts are kept during this retry.
            n = len(self.field.model.flows)
            if coords.block:
                sq = coords.block
                n += len(sq.names) - sq.count
            x[:n] *= 0.5
        if not self.points:
            self.status = "unstable"
            return

        def derivative(par):
            v, transform = coords.image(par)
            jac = self.evaluate(v)[1]
            return jac if transform is None else jac @ transform

        point = least_squares(
            lambda q: self.evaluate(coords.image(q)[0])[0],
            x,
            jac=derivative,
            bounds=(lo, hi),
            x_scale="jac",
            max_nfev=self.budget - self.calls + 1,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        self.status = f"trf_{point.status}"
        if np.isfinite(point.optimality):
            self.optimality = float(point.optimality)


def solve(ev: Intervals, offer: Offer):
    """Trials differ by structure and start only. Keep two distinct legal endpoints."""
    t = ev.t
    f = check_flow(t, offer)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    objective = Objective(
        t, f, kernel.run, Responses(ev, ev.pairs) if ev.pairs else None
    )
    coords = Coordinates.make(t, f, offer)
    try:
        objective.fit(coords)
    except optimize.FAILURES as exc:
        objective.status = type(exc).__name__
    successes = list(optimize._shortlist(objective.points))
    return locks.plain(
        {
            "audits": [solver.simulate(t, f, v) for v in successes],
            "work": objective.log() | {"audits": len(successes)},
            "status": objective.status,
            "optimality": objective.optimality,
            "parameters": len(coords.x),
            "expanded": f.count,
            "progress": optimize.progress(objective.points, objective.status),
        }
    )
