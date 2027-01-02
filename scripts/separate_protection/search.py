"""Same initial coefficient vector, integrator and budget for three searches."""

from __future__ import annotations

from dataclasses import replace
from math import sqrt

import numpy as np

from scripts.boundary_portfolio import continuation
from scripts.feedback_paths import integrate
from scripts.function_revision import field, optimize
from scripts.graph_completion import numeric
from scripts.graph_release import locks
from scripts.joint_admission import fit
from scripts.robust_transfer import models, solver
from scripts.robust_transfer.surgery import Seed

from .metrics import Anchor

SEARCHES = ("levels", "joint", "guided")


def coordinates(t, point, inherited=None):
    """Recover archived Gram charts exactly, otherwise the original coefficient box."""
    seed = Seed.parent(point)
    f = models.build(t.brief, seed.model, seed.addition)
    x = models.allowed(t, f, seed.theta, seed.addition is not None)
    if inherited is not None:
        offer, blocks = inherited
        if offer.seed.identity() != seed.identity():
            raise ValueError("Wrong starting equation")
        coords, delta = continuation.coordinates(t, f, offer, blocks)
    else:
        lo, hi = field.bounds(f, t.data, seed.addition is not None)
        coords = numeric.Coordinates(x.copy(), lo, hi, None)
        delta = 0.0
    return f, coords, delta


class Guided(fit.Objective):
    """Use the same nominal joint criterion, with component-specific penalties."""

    def __init__(self, anchor: Anchor, f, run, reference: fit.Reference):
        super().__init__(anchor.ev.t, f, run, anchor.marks.w, reference, "joint")
        self.anchor = anchor
        self.size += anchor.width

    def residual(self, p, x, jac):
        r, d = super().residual(p, x, jac)
        e = (x[: self.ny] - self.data.reference) * self.weight
        j = jac[: self.ny] * self.weight[:, :, None]
        delta, slope = self.anchor.linearize(e, j)
        scale = 24.0 * sqrt(self.nyobs)
        total = np.concatenate((r, scale * delta))
        self.points[-1] = replace(
            self.points[-1], loss=float(total @ total / self.nyobs)
        )
        return total, np.vstack((d, scale * slope))


def solve(anchor: Anchor, f, coords, reference: fit.Reference, name: str) -> dict:
    """At most two independent numerical audits, without a second start."""
    if name not in SEARCHES:
        raise ValueError("Unknown numerical policy")
    t = anchor.ev.t
    if name in fit.LOSSES:
        return continuation.solve(t, f, coords, anchor.marks.w, reference, name)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    obj = Guided(anchor, f, kernel.run, reference)
    try:
        obj.fit(coords)
    except optimize.FAILURES as exc:
        obj.status = type(exc).__name__
    points = list(optimize._shortlist(obj.points))
    values = [q.loss for q in obj.points if q.feasible and np.isfinite(q.loss)]
    return locks.plain(
        {
            "objective": name,
            "status": obj.status,
            "optimality": obj.optimality,
            "progress": optimize.progress(obj.points, obj.status),
            "work": obj.log() | {"audits": len(points)},
            "first_stable": values[0] if values else None,
            "best_stable": min(values, default=None),
            "audits": [solver.simulate(t, f, q) for q in points],
        }
    )
