"""Matched rollout optimizers with identical opportunities and physical mapping."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from scripts.feedback_paths import integrate
from scripts.function_revision import optimize
from scripts.graph_completion import numeric, offers
from scripts.graph_release import locks
from scripts.guarded_completion import gram
from scripts.information_revision import resolution
from scripts.robust_transfer import solver
from scripts.robust_transfer.surgery import Seed
from scripts.verification_feedback.decisions import ceiling

from .features import Waves

LOSSES = ("levels", "joint")


def values(t, point):
    """A verified rollout including any precision correction, on training knots."""
    return resolution.values(t, Seed.parent(point), point["result"].get("factor", 1))


@dataclass(frozen=True)
class Reference:
    mean: float
    outputs: tuple[float, ...]
    worst: float
    shape: float

    @classmethod
    def measure(cls, t, waves: Waves, incumbent: dict) -> Reference:
        x = values(t, incumbent)
        a = t.loss(x)
        for k in a:
            if not np.allclose(a[k], incumbent["result"][k], rtol=1e-10, atol=1e-13):
                raise ValueError("Different incumbent training losses")
        return cls(
            a["loss"],
            tuple(a["per_target"]),
            max(a["per_event"]),
            waves.report(t, x)["mse"],
        )

    def budget(self, n):
        """Leave half the original excess allowance for precision and other checks."""
        limits = [self.mean, *self.outputs, *([self.worst] * n), self.shape]
        if not all(np.isfinite(v) and v >= 0 for v in limits):
            raise ValueError("Invalid reference metric")
        return np.array([0.5 * (v + ceiling(v)) for v in limits])


def metrics(e, j, lengths, shape, slope):
    """Squared SD loss vector and half-gradients with equal event weighting."""
    ny, n = e.shape
    if n != sum(lengths) or np.any(lengths <= 0) or not ny:
        raise ValueError("Unusable event layout")
    index = np.r_[0, lengths.cumsum()[:-1]]
    err = np.add.reduceat(e**2, index, axis=1) / lengths
    deriv = np.add.reduceat(j * e[:, :, None], index, axis=1) / lengths[:, None]
    v = np.r_[err.mean(), err.mean(axis=1), err.mean(axis=0), shape @ shape]
    g = np.vstack(
        [deriv.mean(axis=(0, 1)), deriv.mean(axis=1), deriv.mean(axis=0), shape @ slope]
    )
    return v, g


def excess(loss, half_gradient, bounds):
    """Positive part of the RMS excess. Inactive rows have zero derivative."""
    if loss.shape != bounds.shape or not np.all(bounds > 0):
        raise ValueError("Wrong budget")
    over = loss > bounds
    v = np.sqrt(loss)
    r = np.maximum(v - np.sqrt(bounds), 0.0)
    j = np.zeros_like(half_gradient)
    j[over] = half_gradient[over] / v[over, None]
    return r, j


class Objective(numeric.Objective):
    """The level and joint arms share integrator, bounds and step allocation."""

    def __init__(self, t, f, run, waves: Waves, reference: Reference, name: str):
        super().__init__(t, f, run, waves.responses)
        if name not in LOSSES or len(reference.outputs) != self.ny:
            raise ValueError("Unsupported optimizer or reference")
        self.shape = waves
        self.targets = reference.budget(len(t.rows))
        self.joint = name == "joint"
        if self.joint:
            self.size += waves.size + len(self.targets)

    def residual(self, p, x, jac):
        r, j = super().residual(p, x, jac)
        if self.joint:
            error = (x[: self.ny] - self.data.reference) * self.weight
            d = jac[: self.ny] * self.weight[:, :, None]
            v, g = self.shape.linearize(error, d)
            scores, derivatives = metrics(error, d, self.data.mesh.batch.sizes, v, g)
            extra, delta = excess(scores, derivatives, self.targets)
            scale = sqrt(self.nyobs)
            r = np.concatenate((r, 0.5 * scale * v, 24.0 * scale * extra))
            j = np.vstack((j, 0.5 * scale * g, 24.0 * scale * delta))
        # The inherited objective records level loss before adding contrasts.
        # Use this actual optimization criterion for both checkpoint shortlists.
        self.points[-1] = replace(self.points[-1], loss=float(r @ r / self.nyobs))
        return r, j


def solve(
    t,
    offer: offers.Offer,
    blocks: tuple[gram.Block, ...],
    waves: Waves,
    reference: Reference,
    name: str,
) -> dict:
    """At most 108 simulations and two independent endpoint audits per start."""
    f = offers.check_flow(t, offer)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    obj = Objective(t, f, kernel.run, waves, reference, name)
    coords = gram.Map.make(t, f, offer, blocks)
    try:
        obj.fit(coords)
    except optimize.FAILURES as exc:
        obj.status = type(exc).__name__
    candidates = list(optimize._shortlist(obj.points))
    return locks.plain(
        {
            "objective": name,
            "status": obj.status,
            "optimality": obj.optimality,
            "progress": optimize.progress(obj.points, obj.status),
            "audits": [solver.simulate(t, f, q) for q in candidates],
            "work": obj.log() | {"audits": len(candidates)},
        }
    )
