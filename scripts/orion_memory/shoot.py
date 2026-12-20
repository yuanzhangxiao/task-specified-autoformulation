"""Analytic RK4 sensitivities of the free, shared-start waveform."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_stability.shoot import Shooting as Base

from .dynamics import NAMES, field


@lru_cache(maxsize=10)
def _kernel(n: int, edge: str):
    import casadi as ca

    dim = len(NAMES)
    z = ca.SX.sym("z", 5)
    tangent = ca.SX.sym("tangent", 5, dim)
    p = ca.SX.sym("p", dim)
    params = ca.vertsplit(p)
    knot = ca.SX.sym("knot", 5)
    dt, left, right, reset, y0 = ca.vertsplit(knot)
    start = ca.if_else(reset, ca.vertcat(0, p[10], p[11], 0, y0), z)

    def f(state, u):
        return ca.vertcat(*field(ca.vertsplit(state), u, params, edge, ca))

    a = f(start, left)
    b = f(start + dt * a / 2, (left + right) / 2)
    c = f(start + dt * b / 2, (left + right) / 2)
    d = f(start + dt * c, right)
    y = start + (dt / 6) * (a + 2 * (b + c) + d)
    jac = ca.jacobian(y, p) + ca.jacobian(y, z) @ ca.if_else(reset, 0.0, tangent)
    step = ca.Function(
        "step",
        [ca.vertcat(z, ca.vec(tangent)), p, knot],
        [ca.vertcat(y, ca.vec(jac)), ca.horzcat(y[-1], jac[-1, :]).T],
    )
    theta = ca.MX.sym("theta", dim)
    knots = ca.MX.sym("knots", 5, n)
    _, values = step.mapaccum(n)(ca.DM.zeros(5 * (dim + 1)), theta, knots)
    return ca.Function("rollout", [theta, knots], [ca.densify(values)])


class Shooting(Base):
    """No derivative of the observed waveform enters the dynamics."""

    def __init__(self, events: list[Event], edge: str, factor: int = 1):
        signals, ends, times, y = [], [], [], []
        self.slices = []
        steps = offset = 0
        for e in events:
            grid, last = mesh(e, STEP, factor)
            x = np.zeros((len(grid), 5))
            x[:, :3] = grid
            x[0, 3:] = 1.0, e.y[0]
            signals.append(x)
            ends.append(last + steps)
            steps += len(grid)
            y.append(e.y[1:])
            times.append((e.t[1:] - e.t[0]) / (e.t[-1] - e.t[0]))
            self.slices.append(slice(offset, offset + len(last)))
            offset += len(last)
        self.times = times
        self.y = np.concatenate(y)
        self.w = self.weights(1.0)
        self.ends = np.concatenate(ends)
        self.signals = np.vstack(signals)
        self.point = np.empty(len(NAMES))
        self.values = np.empty((steps, len(NAMES) + 1))
        self.kernel = _kernel(steps, edge)
        self.handle, self.run = self.kernel.buffer()
        self.handle.set_arg(0, memoryview(self.point))
        self.handle.set_arg(1, memoryview(self.signals.ravel()))
        self.handle.set_res(0, memoryview(self.values.ravel()))
