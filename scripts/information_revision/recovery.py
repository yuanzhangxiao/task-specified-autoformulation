"""Constrained trajectory and response fits in the existing numerical envelope."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from scripts.feedback_paths import integrate
from scripts.function_revision import field, optimize
from scripts.graph_release import locks
from scripts.integration_audit.training import cone, edges
from scripts.process_evidence import loss
from scripts.robust_transfer import models, solver
from scripts.verification_feedback.decisions import ceiling

from .waveforms import Responses


def limits(priors: list[dict], ny: int):
    """Simultaneously inherit the strongest of each existing veto."""
    cells = np.array([p["result"]["per_target"] for p in priors])
    events = np.array([p["result"]["per_event"] for p in priors])
    if (
        not len(priors)
        or cells.shape != (len(priors), ny)
        or events.ndim != 2
        or not np.isfinite(cells).all()
        or not np.isfinite(events).all()
        or cells.min() < 0.0
        or events.min() < 0.0
    ):
        raise ValueError("Invalid prior losses")
    raw = np.r_[cells.min(axis=0), events.max(axis=1).min()]
    return np.sqrt([ceiling(v) for v in raw])


def protection(sizes, e, d, threshold):
    """Positive part of the excess RMSE with the exact analytic derivative.

    The worst-event limit applies to each event, the companion limit to each
    output. This guides the search. Only an independent replay can admit it.
    """
    ny, n = e.shape
    if d.shape[:2] != e.shape or sizes.sum() != n:
        raise ValueError("Wrong derivative shape")
    starts = np.cumsum(np.r_[0, sizes[:-1]])
    per_event = np.add.reduceat((e**2).sum(axis=0), starts) / (ny * sizes)
    weights = np.repeat(1 / (sizes * len(sizes)), sizes)
    per_target = (e**2) @ weights
    rms = np.sqrt(np.r_[per_target, per_event])
    numerator = np.vstack(
        (
            np.einsum("ij,ijk,j->ik", e, d, weights),
            np.add.reduceat(np.einsum("ij,ijk->jk", e, d), starts)
            / (ny * sizes)[:, None],
        )
    )
    gap = rms - np.r_[threshold[:-1], np.repeat(threshold[-1], len(per_event))]
    jac = numerator / np.where(gap > 0, rms, 1.0)[:, None]
    jac[gap <= 0] = 0
    return np.maximum(0.0, gap), jac


def isolated(f, addition, targets):
    """Coordinates with no directed path to a protected measured trajectory."""
    ancestors = set()
    for name in targets:
        ancestors.update(cone(f.model.edges, name))
    free = np.zeros(f.count, dtype=bool)
    for i, v in enumerate(f.model.flows):
        free[i] = all(k[1:] not in ancestors for k in v.effects)
        if i in f.widths:
            free[f.widths[i]] = free[i]
    for pos, index in f.initials.items():
        free[index] = f.states[pos] not in ancestors
    if addition is not None:
        free[-1] = addition["target"] not in ancestors
    return free


def settings(ev, parent, seed, slot):
    """Charge a focus slot and a private slot only when there is a valid contrast."""
    if slot not in range(3):
        raise ValueError("Unregistered start")
    uncovered = ev.missing(edges(parent["model"]))
    responses = Responses(ev, uncovered) if uncovered else None
    focus = {v.target for v in uncovered}
    others = [s for s in ev.t.brief.y if s not in focus]
    # A different cut or an old warm endpoint can change other trajectories
    # before optimization, so a restriction there would be misleading.
    restricted = bool(
        slot == 1
        and focus
        and others
        and seed.link
        and not seed.link.get("replaced")
        and seed.link.get("replaced") != 0
        and not seed.cut
        and "indices" in seed.link
    )
    f = models.build(ev.t.brief, seed.model, seed.addition)
    free = np.ones(f.count, dtype=bool)
    if restricted:
        private = isolated(f, seed.addition, others)
        if private[seed.link["indices"]].all():
            free = private
        else:
            restricted = False
    return f, free, others if restricted else [], responses if slot == 2 else None


class Guarded(loss.Fit):
    """Retain the native equal-event objective and signed domain treatment."""

    def __init__(self, t, f, kernel, priors, response):
        if not np.all(t.measured):
            raise ValueError("Require complete training endpoints")
        super().__init__(t.data, f, kernel, [], optimize.LIMIT)
        self.response = response
        self.threshold = limits(priors, self.ny)
        self.multiplier = np.sqrt(self.nyobs)
        self.size += self.ny + len(self.design.sizes)
        if self.response:
            self.size += len(response.scale)
        self.scores = []
        self.optimality = None
        self.active_bounds = []

    def residual(self, p, x, jac):
        r, j = super().residual(p, x, jac)
        e = (x[: self.ny] - self.data.reference) * self.weight
        d = jac[: self.ny] * self.weight[:, :, None]
        excess, derivative = protection(self.design.sizes, e, d, self.threshold)
        extra = [16 * self.multiplier * excess]
        slopes = [16 * self.multiplier * derivative]
        if self.response:
            extra.append(self.multiplier * self.response.apply(e))
            slopes.append(self.multiplier * self.response.apply(d))
        values = np.concatenate([r, *extra])
        total = float(values @ values) / self.nyobs
        self.scores.append((float(excess.max()), total))
        return values, np.vstack([j, *slopes])

    def bounded(self, start, free, lo, hi):
        def fill(q):
            v = start.copy()
            v[free] = q
            return v

        if not free.any():
            self.status = "no_private_coordinates"
            return
        p = start.copy()
        for _ in range(7):
            gap = np.minimum(1e-9 * (1 + hi - lo), 0.25 * (hi - lo))
            p[free] = np.clip(p, lo + gap, hi - gap)[free]
            self.evaluate(p)
            if self.points:
                break
            m = len(self.field.model.flows)
            p[:m] = np.where(free[:m], 0.25 * p[:m], p[:m])
        if not self.points:
            self.status = "unstable"
            return
        result = least_squares(
            lambda q: self.evaluate(fill(q))[0],
            p[free],
            jac=lambda q: self.evaluate(fill(q))[1][:, free],
            bounds=(lo[free], hi[free]),
            x_scale="jac",
            max_nfev=self.budget - self.calls + 1,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        self.status = f"trf_{result.status}"
        self.optimality = (
            float(result.optimality) if np.isfinite(result.optimality) else None
        )
        self.active_bounds = np.flatnonzero(free)[result.active_mask != 0].tolist()

    def selected(self):
        """One best protected checkpoint then the best distinct ordinary fit."""
        legal = [
            i
            for i, x in enumerate(self.points)
            if x.feasible and np.isfinite(self.scores[i]).all() and np.isfinite(x.loss)
        ]
        if not legal:
            return []

        def protected(i):
            gap, full = self.scores[i]
            return (gap > 0.0, full)

        def ordinary(i):
            return self.points[i].loss

        first = min(legal, key=protected)
        a = self.points[first]
        other = [i for i in legal if not np.array_equal(a.theta, self.points[i].theta)]
        if not other:
            return [a.theta]
        return [a.theta, self.points[min(other, key=ordinary)].theta]


def run(ev, parent, protect, seed, slot):
    """A deterministic, signed, checkpointed optimization unit, same caps as before."""
    t = ev.t
    f, free, held, response = settings(ev, parent, seed, slot)
    start = models.allowed(t, f, seed.theta, seed.addition is not None)
    lo, hi = field.bounds(f, t.data, seed.addition is not None)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    job = Guarded(t, f, kernel.run, [parent, *protect], response)
    try:
        job.bounded(start, free, lo, hi)
    except optimize.FAILURES as exc:
        job.status = type(exc).__name__
    audits = [solver.simulate(t, f, v) for v in job.selected()]
    for endpoint in audits:
        if not np.array_equal(np.asarray(endpoint["theta"])[~free], start[~free]):
            raise ArithmeticError("Changed a protected coefficient")
    return locks.plain(
        {
            "work": job.log() | {"audits": len(audits)},
            "progress": optimize.progress(job.points, job.status),
            "audits": audits,
            "method": {
                "free": np.flatnonzero(free).tolist(),
                "held": held,
                "paired": bool(response),
                "threshold": job.threshold.tolist(),
                "scaled_gradient_inf": job.optimality,
                "at_bounds": job.active_bounds,
                "convergence": "local_termination"
                if job.status in {"trf_1", "trf_2", "trf_3", "trf_4"}
                else "unresolved",
            },
        }
    )
