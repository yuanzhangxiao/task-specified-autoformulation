"""Differentiate complete simulations and screen proposed changes in batches."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh

from . import edits


@lru_cache(maxsize=4)
def _kernel(terms: tuple[str, ...], length: int, sensitivities: bool, cut: bool):
    """Forward sensitivities of RK4 with a causal restart at each measured start."""
    import casadi as ca

    count = edits.N + len(terms)
    n = count if sensitivities else 0
    z = ca.SX.sym("z", 4)
    p = ca.SX.sym("p", count)
    dz = ca.SX.sym("dz", 4, n)
    knot = ca.SX.sym("k", 5)
    dt, left, right, fresh, y0 = ca.vertsplit(knot)
    start = ca.if_else(fresh, ca.vertcat(0, p[10], p[11], y0), z)
    pp = ca.vertsplit(p)
    mid = (left + right) / 2

    def f(state, command):
        return ca.vertcat(
            *edits.field(ca.vertsplit(state), command, pp, terms, ca, cut)
        )

    a = f(start, left)
    b = f(start + dt * a / 2, mid)
    c = f(start + dt * b / 2, mid)
    d = f(start + dt * c, right)
    s = start + dt * (a + 2 * b + 2 * c + d) / 6
    if sensitivities:
        jac = ca.jacobian(s, p) + ca.jacobian(s, z) @ dz
        inp = ca.vertcat(z, ca.vec(dz))
        out = ca.vertcat(s, ca.vec(jac))
        y = ca.horzcat(s[-1], jac[-1, :]).T
    else:
        inp, out, y = z, s, s
    step = ca.Function("advance", [inp, p, knot], [out, y])
    params = ca.MX.sym("coefficients", count)
    signal = ca.MX.sym("forcing", 5, length)
    _, values = step.mapaccum(length)(ca.DM.zeros(4 * (1 + n)), params, signal)
    return ca.Function("simulate", [params, signal], [ca.densify(values)])


class Inputs:
    """Cached step mesh. Target arrays never enter the simulation kernel."""

    def __init__(self, data: list[Event], factor: int = 1):
        if not data or factor < 1:
            raise ValueError("No integration design")
        blocks = []
        ends = []
        weights = []
        self.lengths = []
        offset = 0
        for e in data:
            grid, last = mesh(e, STEP, factor)
            b = np.zeros((len(grid), 5))
            b[:, :3] = grid
            b[0, 3:] = [1.0, e.y[0]]
            blocks.append(b)
            ends.append(offset + last)
            offset += len(grid)
            weights.append(np.full(len(last), 1 / np.sqrt(len(data) * len(last))))
            self.lengths.append(len(last))
        self.steps = np.vstack(blocks)
        self.take = np.concatenate(ends)
        self.w = np.concatenate(weights)


class Flow:
    """Fixed storage for one candidate on the current set of commands."""

    def __init__(self, grid: Inputs, terms: tuple[str, ...], *, jac=True, cut=False):
        edits.validate(terms)
        self.grid = grid
        self.terms = terms
        self.point = np.empty(edits.N + len(terms))
        width = len(self.point) + 1 if jac else 4
        self.values = np.empty((len(grid.steps), width))
        self.kernel = _kernel(terms, len(grid.steps), jac, cut)
        self.handle, self.run = self.kernel.buffer()
        self.handle.set_arg(0, memoryview(self.point))
        self.handle.set_arg(1, memoryview(self.grid.steps.ravel()))
        self.handle.set_res(0, memoryview(self.values.ravel()))

    def evaluate(self, p: np.ndarray) -> np.ndarray:
        if p.shape != self.point.shape or not np.all(np.isfinite(p)):
            raise ValueError("Wrong coefficient vector")
        self.point[:] = p
        self.run()
        values = self.values[self.grid.take]
        if (
            self.handle.ret()
            or not np.isfinite(values).all()
            or np.abs(values).max() > 1e25
        ):
            raise ValueError("Unresolved simulation")
        return values


def linearize(
    grid: Inputs,
    terms: tuple[str, ...],
    p: np.ndarray,
    extra: tuple[str, ...],
    batch: int = 32,
) -> np.ndarray:
    """Evaluate the previous point and the marginal of every edit at zero."""
    edits.validate((*terms, *extra))
    if batch <= 0:
        raise ValueError("Invalid batch")
    output = Flow(grid, terms).evaluate(p)
    blocks = [output]
    for start in range(0, len(extra), batch):
        add = extra[start : start + batch]
        values = Flow(grid, (*terms, *add)).evaluate(np.r_[p, np.zeros(len(add))])
        if not np.allclose(values[:, 0], output[:, 0], atol=1e-9, rtol=1e-9):
            raise ValueError("Candidate at zero changed the previous curve")
        blocks.append(values[:, -len(add) :])
    return np.column_stack(blocks)
