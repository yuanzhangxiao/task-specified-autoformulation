"""Bounded shooting. Auxiliary derivative injection is removed before selection."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_feedback.optimize import _derivatives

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


class Shooting:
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

    def weights(self, horizon: float):
        """Equal event losses over the first fraction of each duration."""
        blocks = []
        for t in self.times:
            valid = t <= horizon
            if not valid.any():
                valid[0] = True
            blocks.append(valid / np.sqrt(len(self.times) * valid.sum()))
        return np.concatenate(blocks)

    def evaluate(self, p):
        self.point[:] = p
        self.run()
        result = self.values[self.ends]
        if (
            self.handle.ret()
            or not np.isfinite(result).all()
            or np.max(abs(result)) > 1.0e30
        ):
            raise ValueError("Numerically unresolved shooting trial")
        return result[:, 0], result[:, 1:]

    def loss(self, p):
        residual = self.w * (self.evaluate(p)[0] - self.y)
        return float(residual @ residual)


def refine(
    sim: Shooting, point, indices, cap: int, strength: float = 0.0, horizon: float = 1.0
) -> dict:
    """Retain the best finite iterate and record the unforced whole-event loss."""
    best = np.inf
    kept = None
    bad = 0
    weight = sim.weights(horizon)
    use = np.flatnonzero(weight)
    p = np.array(point, dtype=float)
    buf = {}

    def residual(values):
        nonlocal best, kept, bad
        trial = p.copy()
        trial[indices] = values
        try:
            y, j = sim.evaluate(trial)
        except (ArithmeticError, ValueError):
            bad += 1
            buf["jac"] = np.zeros((len(use), len(indices)))
            return np.full(len(use), 1.0e10)
        buf["jac"] = weight[use, None] * j[use][:, indices]
        res = weight[use] * (y[use] - sim.y[use])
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
        "stage_loss": best,
        "rollout_loss": loss,
        "converged": bool(result.success and np.array_equal(result.x, kept[indices])),
        "status": result.message,
        "optimality": float(result.optimality),
        "active": [
            NAMES[i] for i, a in zip(indices, result.active_mask, strict=True) if a
        ],
    }
