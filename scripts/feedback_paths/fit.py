"""Fit one nomination with a common, hard-capped numerical budget."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .graph import Model, missing
from .integrate import (
    CHECK,
    FINE,
    TRAIN,
    Data,
    Field,
    Integrator,
    Mesh,
    domain_errors,
    local_kernel,
)
from .public import Brief

LIMIT = 36
LOCAL = 10
ACTIVE = 1e-7


def rate(data: Data) -> float:
    """An empirical time scale from standardized training increments."""
    dy = (data.reference - data.prior) * data.mesh.weight[:, None]
    speeds = np.sqrt(np.mean((dy / data.mesh.batch.delta) ** 2, axis=1))
    return float(np.clip(np.median(speeds), 0.08, 2.0))


def initialize(field: Field, data: Data, start: int):
    """Dimensionless, data-scaled starts. No identities or role descriptions."""
    if start not in (0, 1):
        raise ValueError("Unknown start")
    speed = rate(data) * (0.45 if start == 0 else 2.2)
    lower = np.zeros(field.count)
    cap = min(100.0, 6.0 / np.max(data.mesh.batch.delta))
    upper = np.full(field.count, cap)
    p = np.full(field.count, speed)
    for j, f in enumerate(field.model.flows):
        if f.free:
            lower[j] = -cap
            p[j] = 0.0
        if not f.factors:
            p[j] *= 0.5
    for j in field.widths.values():
        lower[j], upper[j], p[j] = 0.005, 50.0, (0.35 if not start else 1.1)
    for i, j in field.initials.items():
        signed = field.model.hidden[i - len(data.mesh.unit)] == "signed"
        lower[j], upper[j] = (-100.0 if signed else 0.0), 100.0
        p[j] = (0.0 if signed else 0.5) if start == 0 else 1.0
    return np.clip(p, lower + 1e-10, upper - 1e-10), lower, upper


@dataclass
class Best:
    theta: np.ndarray | None = None
    error: float = np.inf
    calls: int = 0
    bad: int = 0


class Objective:
    """Return the exact trial residual/Jacobian pair once for each point."""

    def __init__(self, field: Field, data: Data, run, budget: int):
        self.field = field
        self.data = data
        self.run = run
        self.budget = budget
        self.best = Best()
        self.last = None
        self.y = len(data.mesh.unit)
        self.signed = np.array([k != "unspecified" for k in data.mesh.domains])
        self.stocks = [
            i for i, v in enumerate(field.model.hidden, self.y) if v == "stock"
        ]
        self.size = data.reference.size + len(self.stocks) * data.reference.shape[1]

    def evaluate(self, theta):
        if self.last is not None and np.array_equal(self.last[0], theta):
            return self.last[1]
        if self.best.calls >= self.budget:
            raise RuntimeError("Lost trial accounting")
        self.best.calls += 1
        v, slope = self.run(theta)
        values = self.field.values(v, theta)
        valid = (
            np.isfinite(values).all()
            and np.isfinite(slope).all()
            and np.max(abs(values)) <= 1e6
            and np.max(abs(slope)) <= 1e15
        )
        if not valid:
            self.best.bad += 1
            result = (np.full(self.size, 1e9), np.zeros((self.size, len(theta))))
        else:
            w = self.data.mesh.weight[:, None]
            residual = (v[: self.y] - self.data.reference) * w
            jac = slope[: self.y] * w[:, :, None]
            violation = (v[: self.y] < 0) & self.signed[:, None]
            raw = float(np.mean(residual**2))
            # Positive gain signs alone do not ensure positive state levels.
            residual[violation] *= 8
            jac[violation] *= 8
            r, j = [residual.ravel()], [jac.reshape(-1, len(theta))]
            clean = not np.any(violation)
            for i in self.stocks:
                negative = values[i] < 0
                clean = clean and not np.any(negative)
                r.append(np.minimum(values[i], 0.0) * 10.0)
                dv = slope[i].copy()
                dv[:, self.field.initials[i]] += 1.0
                j.append(10.0 * dv * negative[:, None])
            result = (np.concatenate(r), np.vstack(j))
            if clean and raw < self.best.error:
                self.best.theta, self.best.error = theta.copy(), raw
        self.last = theta.copy(), result
        return result

    def solve(self, initial, low, high):
        """Shrink an unstable start inside the same budget, then optimize."""
        p = initial.copy()
        while self.best.calls < self.budget - 1:
            # Give the optimizer a strictly interior start. Otherwise its
            # boundary shift can silently require another rollout evaluation.
            gap = np.minimum((high - low) / 4, 1e-8 * (1 + high - low))
            p = np.clip(p, low + gap, high - gap)
            self.evaluate(p)
            if self.best.bad < self.best.calls:
                break
            p[: len(self.field.model.flows)] *= 0.25
        if self.best.bad == self.best.calls:
            return p
        fit = least_squares(
            lambda x: self.evaluate(x)[0],
            p,
            jac=lambda x: self.evaluate(x)[1],
            bounds=(low, high),
            x_scale="jac",
            max_nfev=self.budget - self.best.calls + 1,
            ftol=1.0e-10,
            xtol=1.0e-10,
            gtol=1.0e-10,
        )
        return fit.x


def edge_profile(field: Field, mesh: Mesh, x: np.ndarray, theta) -> list[dict]:
    """Net direct partials over fitted paths after opposing terms have combined."""
    b = mesh.batch
    # Include the pre-intervention points, including the measured starts.
    states = np.roll(x, 1, axis=1)
    reset = b.reset.astype(bool)
    states[:, reset] = 0.0
    states[: len(mesh.unit), reset] = b.initials
    states = np.hstack((states, x))
    forcings = np.hstack((b.left, b.right))
    partial = field.slopes(states, forcings, theta)
    coord = np.vstack((field.values(states, theta), forcings))
    names = (*field.states, *field.supplied)
    result = []
    for s, t in sorted(field.model.edges):
        i, j = names.index(s), names.index(t)
        d = partial[j, i]
        if not np.all(np.isfinite(d)):
            raise ArithmeticError("Nonfinite partial")
        strength = float(
            np.max(abs(d)) * np.ptp(coord[i]) / max(np.ptp(coord[j]), 1e-8)
        )
        tol = max(1e-10, float(np.max(abs(d))) * 1e-7)
        sign = "zero"
        if np.max(d) > tol:
            sign = "mixed" if np.min(d) < -tol else "+"
        elif np.min(d) < -tol:
            sign = "-"
        result.append(
            {
                "source": s,
                "target": t,
                "min": float(np.min(d)),
                "max": float(np.max(d)),
                "strength": strength,
                "sign": sign,
                "active": strength >= ACTIVE and sign != "zero",
            }
        )
    return result


def check(field: Field, mesh: Mesh, point: np.ndarray):
    """Independent mesh refinements over each complete event. Never clip."""
    if point.shape != (field.count,) or not np.isfinite(point).all():
        raise ValueError("Wrong parameter vector")
    coarse, a = Integrator(field, mesh, CHECK).run(point)
    fine, b = Integrator(field, mesh, FINE).run(point)
    issues = sorted({e for z in (a, b) for e in domain_errors(field, mesh, z, point)})
    if issues:
        return None, {"issues": issues}
    diff = (fine - coarse)[: len(mesh.unit)] * mesh.weight[:, None]
    rms = float(np.sqrt(np.mean(diff**2)))
    worst = float(np.max(abs(diff)))
    if rms > 1e-3 or worst > 1e-2:
        issues.append("mesh discrepancy")
    return fine, {"issues": issues, "mesh_rms": rms, "mesh_max": worst}


def train(brief: Brief, data: Data, model: Model, start: int) -> dict:
    """Use interval errors to start, and whole-event errors to decide."""
    f = Field.build(brief, model)
    p, low, high = initialize(f, data, start)
    sim = Integrator(f, data.mesh, TRAIN, tangent=True)
    local = Objective(f, data, local_kernel(sim, data), LOCAL)
    point = local.solve(p, low, high)
    roll = Objective(f, data, sim.run, LIMIT - local.best.calls)
    roll.solve(point, low, high)
    work = {
        "local": local.best.calls,
        "rollout": roll.best.calls,
        "unstable": local.best.bad + roll.best.bad,
        "audits": 0,
    }
    best = roll.best.theta
    if best is None:
        return {"work": work, "issues": ["no stable domain-respecting trial"]}
    x, audit = check(f, data.mesh, best)
    work["audits"] = 2
    rec = {"work": work, "theta": best.tolist(), **audit}
    if audit["issues"]:
        return rec
    profile = edge_profile(f, data.mesh, x, best)
    live = {(s["source"], s["target"]) for s in profile if s["active"]}
    rec["issues"] = missing(brief, model.z, live)
    errors = (x[: len(brief.y)] - data.reference) * data.mesh.weight[:, None]
    parts = np.split(errors, np.cumsum(data.mesh.batch.sizes)[:-1], axis=1)
    score = np.array([np.mean(chunk**2, axis=1) for chunk in parts])
    return rec | {
        "edges": profile,
        "loss": float(score.mean()),
        "per_target": score.mean(axis=0).tolist(),
        "per_event": score.mean(axis=1).tolist(),
    }
