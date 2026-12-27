"""Continuous first variations for independent controlled experiments.

Follow the original fitted equations. Drive hidden states with clamped measured
paths or free the entire system. No post-start measurements are regressors.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.graph_release.flow_solve import _step

from .system import System


@dataclass(frozen=True)
class Blocks:
    """Responses of a rate (or a readout) and of hidden rates to signals, states."""

    a: ca.SX
    b: ca.SX
    c: ca.SX
    d: ca.SX


def blocks(s: System) -> Blocks:
    """w comprises measured differential variables followed by movable signals."""
    m = s.measured
    v = s.rhs[:m] if s.observation is None else s.observation
    g = s.rhs[m:]
    u = s.signals[: len(s.u)]
    w = ca.vertcat(s.x[:m], u) if m else u
    z = s.x[m:]
    return Blocks(*(ca.simplify(ca.jacobian(f, q)) for f in (v, g) for q in (w, z)))


def _tangents(s: System, j: Blocks):
    m, nu = s.measured, len(s.u)
    e = ca.SX.sym("clamped", s.z, m + nu)
    rate = [s.rhs, ca.vec(j.d @ e + j.c)]
    start = [s.x, ca.vec(e)]
    via = j.b @ e
    if s.observation is None:
        # Normal response to a sustained input. Compare to a version with
        # the whole hidden trajectory held at reference, not frozen in time.
        x = ca.SX.sym("free", s.x.numel(), nu)
        y = ca.SX.sym("blocked", m, nu)
        xdot = ca.jacobian(s.rhs, s.x) @ x + ca.jacobian(s.rhs, s.signals[:nu])
        ydot = j.a[:, :m] @ y + j.a[:, m:]
        start.extend((ca.vec(x), ca.vec(y)))
        rate.extend((ca.vec(xdot), ca.vec(ydot)))
        response, frozen = x[:m, :], y
    else:
        response, frozen = j.a + via, j.a
    return ca.vertcat(*start), ca.vertcat(*rate), [via, response, frozen]


def simulate(s: System, joint, rhs, steps: int) -> np.ndarray:
    """A complete event reset includes sensitivities and fixed initial values."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Positive substep count required")
    system = ca.Function("joint_rates", [joint, s.signals, ca.SX.sym("unused")], [rhs])
    n = len(s.delta)
    kernel = _step(system, steps, False, False).mapaccum(n)
    initial = np.zeros((joint.numel(), n))
    initial[: s.x.numel(), s.reset] = s.start
    flags = np.zeros((1, n))
    flags[:, s.reset] = 1
    values, _ = kernel(
        np.zeros(joint.numel()), initial, flags, s.delta[None, :], s.left, s.right, 0.0
    )
    out = np.asarray(values)
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite augmented simulation")
    return out


def tensor(a: ca.DM, sx: ca.SX) -> np.ndarray:
    """CasADi serializes each matrix by column, then time."""
    return np.asarray(a).reshape(sx.size2(), sx.size1(), -1).transpose(1, 0, 2)


@dataclass(frozen=True)
class Trace:
    predictions: np.ndarray
    # The last axis contains every right endpoint, followed by event starts.
    direct: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    via: np.ndarray
    free: np.ndarray
    frozen: np.ndarray

    @property
    def local(self):
        return np.einsum("izt,zjt->ijt", self.b, self.c)

    @property
    def clamped(self):
        return self.direct + self.via

    @property
    def contrast(self):
        return self.free - self.frozen


def integrate(s: System, steps: int) -> Trace:
    """Sensitivities are per unit change in normalized source units."""
    j = blocks(s)
    joint, rhs, output = _tangents(s, j)
    state = simulate(s, joint, rhs, steps)
    q0 = np.zeros((joint.numel(), len(s.sizes)))
    q0[: s.x.numel()] = s.start
    h = s.x[: s.measured] if s.observation is None else s.observation
    fields = [j.a, j.b, j.c, j.d, *output]
    read = ca.Function("effects", [joint, s.signals], [h, *(ca.vec(x) for x in fields)])
    curves, *signals = read(
        np.hstack((state, q0)), np.hstack((s.right, s.left[:, s.reset]))
    )
    values = [tensor(arr, field) for arr, field in zip(signals, fields, strict=True)]
    if not all(np.isfinite(a).all() for a in (curves, *values)):
        raise ArithmeticError("Nonfinite directional derivatives")
    return Trace(np.asarray(curves)[:, : state.shape[1]], *values)
