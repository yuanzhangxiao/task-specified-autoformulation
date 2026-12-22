"""Map local forcing at one graph location to all measured outputs.

Differentiate the full RK4 interval with independent left and right perturbations.
For screening only, interpolate their amplitudes over each interval. Share an
amplitude across similar simulated input tuples. The actual fit uses neither
interpolation of edits nor binning.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.shape_screen import flow

from . import numeric, system


def _derivative(z, v, y):
    jac = ca.jacobian(y, z)
    args = [z, *v]
    return (
        ca.Function("derivative", args, [y, ca.densify(ca.vec(jac))]),
        ca.Function("plain", args, [y]),
    )


def _steps(law):
    core = law.core
    x, u = system.args(core)
    v = ca.SX.sym("v", u.numel())
    h = ca.SX.sym("h")
    a, b = [ca.SX.sym(name, len(law.ports)) for name in ("a", "b")]
    p = ca.SX(law.point)
    end = numeric.integrate(core, x, u, v, p, a, b, h)
    _, out, levels = core(x, v, p, b)
    if not ca.is_equal(levels[: x.numel()], x):
        raise ValueError("Expected state coordinates first in diagnostic output")
    return (
        _derivative(ca.vertcat(x, a, b), [u, v, h], end),
        _derivative(ca.vertcat(x, b), [v], out),
    )


def _batch(pair, z, *args):
    """Replace undefined local Jacobians only after a two-scale numerical check."""
    f, plain = pair
    values, flat = f(z.T, *(a.T for a in args))
    y = values.full().T
    j = flat.full().T.reshape(len(z), z.shape[1], y.shape[1]).transpose(0, 2, 1)
    bad = np.flatnonzero(~np.isfinite(j).all(axis=(1, 2)))
    if len(bad):
        subset = [a[bad].T for a in args]
        center = z[bad].T
        steps = 0.005 * np.maximum(1.0, abs(center))

        def evaluate(v):
            return plain(center + steps * v[:, None], *subset).full().T

        _, checked = numeric.slopes(evaluate, np.zeros(z.shape[1]))
        j[bad] = checked / steps.T[:, None, :]
    if not np.isfinite(y).all() or not np.isfinite(j).all():
        raise ArithmeticError("Local derivative unresolved")
    return y, j, len(bad)


@dataclass(frozen=True)
class Transition:
    carry: np.ndarray
    left: np.ndarray
    right: np.ndarray
    observe: np.ndarray
    direct: np.ndarray
    reset: np.ndarray
    differences: int

    def propagate(self, site: int, values: np.ndarray) -> np.ndarray:
        """Whole-graph first variation with separate initial resets."""
        if values.ndim != 2 or len(values) != len(self.carry):
            raise ValueError("Misaligned directions")
        n = len(values)
        k = values.shape[1]
        s = np.zeros((self.carry.shape[1], k))
        y = np.empty((n, self.observe.shape[1], k))
        for i in range(n):
            if self.reset[i]:
                s.fill(0.0)
            else:
                s = self.carry[i] @ s
                s += self.left[i, :, site, None] * values[i - 1]
                s += self.right[i, :, site, None] * values[i]
            y[i] = self.observe[i] @ s + self.direct[i, :, site, None] * values[i]
        return y

    def binned(self, site: int, index: np.ndarray, k: int) -> np.ndarray:
        """Propagate all bins together. Only two are active in one interval."""
        n = len(index)
        if index.shape != (len(self.reset),) or min(index) < 0 or max(index) >= k:
            raise ValueError("Misaligned cells")
        s = np.zeros((self.carry.shape[1], k))
        y = np.empty((n, self.observe.shape[1], k))
        for i in range(n):
            q = index[i]
            if self.reset[i]:
                s.fill(0.0)
            else:
                s = self.carry[i] @ s
                s[:, index[i - 1]] += self.left[i, :, site]
                s[:, q] += self.right[i, :, site]
            y[i] = self.observe[i] @ s
            y[i, :, q] += self.direct[i, :, site]
        return y


def trace(law: flow.Law, parts: int, base: numeric.Forecast) -> Transition:
    (start, reset, h, left, right), _ = flow._mesh(law, 1)
    n = start.shape[0]
    m = len(law.ports)
    count = len(h[0])
    reset = reset.ravel().astype(bool)
    actual = base.levels[:, :n]
    prev = np.roll(actual, 1, axis=0)
    prev[reset] = start.T[reset]
    size = n + 2 * m
    a = np.broadcast_to(np.eye(n, size), (count, n, size)).copy()
    step, read = _steps(law)
    ie = np.where(~reset)[0]
    x = prev[ie]
    u = left.T[ie]
    delta = (right.T[ie] - u) / parts
    duration = h.T[ie] / parts
    zeros = np.zeros((len(ie), m * 2))
    differences = 0
    for j in range(parts):
        x, mat, checks = _batch(
            step,
            np.column_stack([x, zeros]),
            u + j * delta,
            u + (j + 1) * delta,
            duration,
        )
        differences += checks
        b, c = mat[:, :, n : n + m], mat[:, :, n + m :]
        temp = mat[:, :, :n] @ a[ie]
        temp[:, :, n : n + m] += b * ((parts - j) / parts) + c * (
            (parts - j - 1) / parts
        )
        temp[:, :, n + m :] += b * (j / parts) + c * ((j + 1) / parts)
        a[ie] = temp
    y, obs, bad = _batch(read, np.column_stack([actual, np.zeros((count, m))]), right.T)
    if not np.allclose(x, actual[ie], atol=1e-9, rtol=1e-9) or not np.allclose(
        y, base.y, atol=1e-9, rtol=1e-9
    ):
        raise ArithmeticError("Local map and rollout do not align")
    if not np.isfinite(a).all():
        raise ArithmeticError("Unstable local dynamics")
    return Transition(
        a[:, :, :n],
        a[:, :, n : n + m],
        a[:, :, n + m :],
        obs[:, :, :n],
        obs[:, :, n:],
        reset,
        differences + bad,
    )


def centers(x: np.ndarray, limit: int = 48):
    """Farthest-first cover in dimensionless driver space with row-order ties."""
    if not 1 <= limit <= 256 or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Bad driver panel")
    used = []
    distances = np.full(len(x), np.inf)
    codes = np.zeros(len(x), int)
    i = int(np.argmin(np.sum(x * x, axis=1)))
    for j in range(limit):
        used.append(i)
        d = np.sum((x - x[i]) ** 2, axis=1)
        codes[d < distances] = j
        distances = np.minimum(distances, d)
        i = int(np.argmax(distances))
        if distances[i] < 1e-22:
            break
    return x[used], codes, float(np.sqrt(max(distances)))
