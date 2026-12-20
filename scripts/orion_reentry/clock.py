"""A bounded change of speed that preserves the matched-start contrast law."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from scripts.orion_cycles import oscillator as cycle
from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_nested.scratch import FAMILIES
from scripts.orion_stability import oscillator as cubic
from scripts.orion_stability.shoot import Shooting

LOOPS = {"v3": cubic, "v4": cycle}
GAIN = "transient_rate_gain"


def bounds(family: str) -> dict:
    """Keep every old coordinate and its original domain."""
    return {**LOOPS[family].BOX, GAIN: (-2.0, 2.0)}


def equations(family: str, edited: bool) -> dict:
    eq = FAMILIES[family].equations()
    if edited:
        eq["normalized_change"] = "input_shape*q/tanh(input_shape)"
        eq["clock"] = (
            "exp(transient_rate_gain*normalized_change^2/(1+normalized_change^2))"
        )
        for key in ("dx/ds", "dv/ds"):
            eq[key] = "clock*(" + eq[key] + ")"
    return eq


def field(state, u, p, family, lib=math, *, cut=False):
    """Scale the driven loop together, leaving the memory and output rates alone."""
    dm, dx, dv, dy = LOOPS[family].field(state, u, p[:-1], lib, cut=cut)
    store = 0.0 if cut else state[0]
    r = (lib.tanh(p[9] * u) - p[9] * store) / lib.tanh(p[9])
    rate = lib.exp(p[-1] * r * r / (1 + r * r))
    return dm, rate * dx, rate * dv, dy


def replay(e: Event, p, family: str, factor: int, *, cut=False) -> np.ndarray:
    """Integrate only from the supplied measured start and shared hidden preparation."""
    grid, ends = mesh(e, STEP, factor)
    p = list(map(float, p))
    z = (0.0, p[10], p[11], float(e.y[0]))
    out = [z]

    def add(step, h):
        return tuple(x + h * v for x, v in zip(z, step, strict=True))

    for i, (h, left, right) in enumerate(grid.tolist()):
        mid = (left + right) / 2
        a = field(z, left, p, family, cut=cut)
        b = field(add(a, h / 2), mid, p, family, cut=cut)
        c = field(add(b, h / 2), mid, p, family, cut=cut)
        d = field(add(c, h), right, p, family, cut=cut)
        total = tuple(
            i1 + 2 * (i2 + i3) + i4 for i1, i2, i3, i4 in zip(a, b, c, d, strict=True)
        )
        z = add(total, h / 6)
        if (
            not all(map(math.isfinite, z))
            or abs(p[9] * z[0]) > 1.00001
            or (family == "v4" and max(abs(z[1]), abs(z[2])) > 1.00001)
        ):
            raise ValueError("Unresolved dynamics or state bounds")
        if i == ends[len(out) - 1]:
            out.append(z)
    return np.asarray(out)


def checked(e: Event, p, family: str) -> tuple[np.ndarray, float]:
    """Keep the same reference mesh at every call. Compare all states."""
    fine = replay(e, p, family, 8)
    for factor in (4, 16):
        gap = float(np.max(np.abs(fine - replay(e, p, family, factor))))
        if gap <= 1e-5:
            return fine[:, -1], gap
    raise ValueError("Refined mesh disagreement")


@lru_cache(maxsize=6)
def kernel(family: str, steps: int):
    """Differentiate RK4 through all events with a common parameter vector."""
    import casadi as ca

    n = len(bounds(family))
    z = ca.SX.sym("z", 4)
    p = ca.SX.sym("p", n)
    sens = ca.SX.sym("sens", 4, n)
    inputs = ca.SX.sym("inputs", 5)
    dt, left, right, reset, start = ca.vertsplit(inputs)
    x = ca.if_else(reset, ca.vertcat(0, p[10], p[11], start), z)

    def f(state, u):
        return ca.vertcat(*field(ca.vertsplit(state), u, ca.vertsplit(p), family, ca))

    a = f(x, left)
    b = f(x + dt * a / 2, (left + right) / 2)
    c = f(x + dt * b / 2, (left + right) / 2)
    d = f(x + dt * c, right)
    y = x + (dt / 6) * (a + 2 * (b + c) + d)
    j = ca.jacobian(y, p) + ca.jacobian(y, z) @ ca.if_else(reset, 0, sens)
    step = ca.Function(
        "flow",
        [ca.vertcat(z, ca.vec(sens)), p, inputs],
        [ca.vertcat(y, ca.vec(j)), ca.horzcat(y[-1], j[-1, :]).T],
    )
    theta = ca.MX.sym("theta", n)
    signals = ca.MX.sym("signals", 5, steps)
    _, obs = step.mapaccum(steps)(ca.DM.zeros(4 * (n + 1)), theta, signals)
    return ca.Function("observations", [theta, signals], [ca.densify(obs)])


class Rollout(Shooting):
    """Use the common shooting weights and buffer protocol without forcing."""

    def __init__(self, events: list[Event], family: str):
        self.family = family
        signals, ends, self.times, self.blocks = [], [], [], []
        offset = steps = 0
        for e in events:
            grid, last = mesh(e, STEP, 2)
            x = np.zeros((len(grid), 5))
            x[:, :3] = grid
            x[0, 3:] = 1, e.y[0]
            signals.append(x)
            ends.append(last + steps)
            self.times.append((e.t[1:] - e.t[0]) / (e.t[-1] - e.t[0]))
            self.blocks.append(slice(offset, offset + len(last)))
            offset += len(last)
            steps += len(grid)
        self.ends = np.concatenate(ends)
        self.y = np.concatenate([e.y[1:] for e in events])
        self.w = self.weights(1.0)
        self.signals = np.vstack(signals)
        self.point = np.empty(len(bounds(family)))
        self.values = np.empty((steps, len(self.point) + 1))
        self.kernel = kernel(family, steps)
        self.handle, self.run = self.kernel.buffer()
        self.handle.set_arg(0, memoryview(self.point))
        self.handle.set_arg(1, memoryview(self.signals.ravel()))
        self.handle.set_res(0, memoryview(self.values.ravel()))
