"""Direct shooting, with optional synchronization and interval-source warm fits."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_feedback.optimize import _derivatives
from scripts.orion_stability.shoot import Shooting as ShootingBase

from .oscillator import HIGH, LOW, NAMES, field


@lru_cache(maxsize=4)
def _kernel(length: int):
    import casadi as ca

    n = len(NAMES)
    z = ca.SX.sym("z", 4)
    params = ca.SX.sym("params", n)
    state_jac = ca.SX.sym("state_jac", 4, n)
    knot = ca.SX.sym("knot", 8)
    dt, start, end, sl, sh, reset, y0, strength = ca.vertsplit(knot)
    x = ca.if_else(reset, ca.vertcat(0, params[10], params[11], y0), z)

    def f(state, u, dy):
        dm, dx, dv, output = field(ca.vertsplit(state), u, ca.vertsplit(params), ca)
        correction = strength * (dy - output) / (params[13] * params[14])
        return ca.vertcat(dm, dx + correction, dv, output)

    a = f(x, start, sl)
    b = f(x + dt * a / 2, (start + end) / 2, (sl + sh) / 2)
    c = f(x + dt * b / 2, (start + end) / 2, (sl + sh) / 2)
    d = f(x + dt * c, end, sh)
    y = x + (dt / 6) * (a + 2 * (b + c) + d)
    jac = ca.jacobian(y, params) + ca.jacobian(y, z) @ ca.if_else(reset, 0.0, state_jac)
    step = ca.Function(
        "step",
        [ca.vertcat(z, ca.vec(state_jac)), params, knot],
        [ca.vertcat(y, ca.vec(jac)), ca.horzcat(y[-1], jac[-1, :]).T],
    )
    p = ca.MX.sym("p", n)
    signal = ca.MX.sym("signal", 8, length)
    _, values = step.mapaccum(length)(ca.DM.zeros(4 * (n + 1)), p, signal)
    return ca.Function("rollout", [p, signal], [ca.densify(values)])


class Shooting(ShootingBase):
    """Shared initial preparation, exact sensitivities through every RK4 step."""

    def __init__(self, events: list[Event], factor: int = 1):
        signals = []
        ends = []
        y = []
        times = []
        n = 0
        for e in events:
            grid, last = mesh(e, STEP, factor)
            x = np.zeros((len(grid), 8))
            x[:, :3] = grid
            dy = _derivatives(e)[0]
            slopes = np.interp(np.arange(len(grid) + 1), np.r_[0, last + 1], dy)
            x[:, 3] = slopes[:-1]
            x[:, 4] = slopes[1:]
            x[0, 5:7] = 1.0, e.y[0]
            signals.append(x)
            ends.append(n + last)
            n += len(grid)
            y.append(e.y[1:])
            times.append((e.t[1:] - e.t[0]) / (e.t[-1] - e.t[0]))
        self.dt = np.concatenate([np.diff(e.t) for e in events])
        self.starts = np.cumsum([0] + [len(e.t) - 1 for e in events[:-1]])
        self.times = times
        self.y = np.concatenate(y)
        self.w = self.weights(1.0)
        self.ends = np.concatenate(ends)
        self.signals = np.vstack(signals)
        self.point = np.empty(len(NAMES))
        self.values = np.empty((n, 1 + len(NAMES)))
        self.kernel = _kernel(n)
        self.handle, self.run = self.kernel.buffer()
        self.handle.set_arg(0, memoryview(self.point))
        self.handle.set_arg(1, memoryview(self.signals.ravel()))
        self.handle.set_res(0, memoryview(self.values.ravel()))

    def source(self, residual, rate):
        """Exact exponentially weighted interval contrast of residuals or Jacobians."""
        left = np.roll(residual, 1, axis=0)
        left[self.starts] = 0.0
        denom = -np.expm1(-rate * self.dt)
        if residual.ndim == 2:
            denom = denom[:, None]
        return rate * (left + (residual - left) / denom)


def refine(
    sim: Shooting,
    point,
    indices,
    cap: int,
    strength: float = 0.0,
    horizon: float = 1.0,
    source_weight: float = 0.0,
) -> dict:
    """Retain the best finite iterate and record the unforced whole-event loss."""
    best = np.inf
    kept = None
    bad = 0
    weight = sim.weights(horizon)
    use = np.flatnonzero(weight)
    p = np.array(point, dtype=float)
    # Anchor the interval contrast to a fixed rate for the entire stage.
    rate = p[1]
    size = len(use) * (1 + int(bool(source_weight)))
    buf = {}

    def residual(values):
        nonlocal best, kept, bad
        trial = p.copy()
        trial[indices] = values
        try:
            y, j = sim.evaluate(trial)
        except (ArithmeticError, ValueError):
            bad += 1
            buf["jac"] = np.zeros((size, len(indices)))
            return np.full(size, 1.0e10)
        err = y - sim.y
        buf["jac"] = weight[use, None] * j[use][:, indices]
        res = weight[use] * err[use]
        if source_weight:
            w = weight[use] * source_weight
            term = sim.source(j, rate)[use][:, indices]
            buf["jac"] = np.vstack([buf["jac"], w[:, None] * term])
            res = np.r_[res, w * sim.source(err, rate)[use]]
        loss = float(res @ res)
        if loss < best:
            best = loss
            kept = trial
        return res

    sim.signals[:, 7] = strength
    try:
        result = least_squares(
            residual,
            p[indices],
            jac=lambda _: buf["jac"],
            bounds=(LOW[indices], HIGH[indices]),
            x_scale="jac",
            max_nfev=cap,
            ftol=1.0e-8,
        )
    finally:
        sim.signals[:, 7] = 0.0
    if kept is None:
        return {
            "failure": "No finite iterate",
            "evaluations": int(result.nfev),
            "bad": bad,
        }
    try:
        loss = sim.loss(kept)
    except (ArithmeticError, ValueError):
        loss = None
    return {
        "point": kept.tolist(),
        "evaluations": int(result.nfev),
        "bad": bad,
        "strength": strength,
        "horizon": horizon,
        "source_weight": source_weight,
        "reference_decay": float(rate),
        "fitted": [NAMES[i] for i in indices],
        "stage_loss": best,
        "rollout_loss": loss,
        "converged": bool(result.success and np.array_equal(result.x, kept[indices])),
        "status": result.message,
        "optimality": float(result.optimality),
        "active": [
            NAMES[i] for i, a in zip(indices, result.active_mask, strict=True) if a
        ],
    }
