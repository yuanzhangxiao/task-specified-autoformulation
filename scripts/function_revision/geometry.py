"""Whole-trajectory directions for a candidate change of one differential rate."""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.feedback_paths import integrate
from scripts.graph_release import flow_solve
from scripts.shape_screen.choice import Panel


def designs(data: integrate.Data) -> list[list[int]]:
    """Keep repeated experiments with identical schedules and starts together."""
    batch = data.mesh.batch
    grouped = {}
    for i, r in enumerate(_slices(batch.sizes)):
        # Use the grid, applied inputs and measured starts, never labels or
        # post-initial observations. Equal numeric values include signed zeros.
        group = (
            tuple(batch.initials[:, i]),
            tuple(batch.delta[r]),
            tuple(batch.left[:, r].ravel()),
            tuple(batch.right[:, r].ravel()),
        )
        grouped.setdefault(group, []).append(i)
    return list(grouped.values())


def _slices(sizes):
    start = 0
    for n in sizes:
        yield slice(start, start + int(n))
        start += int(n)


def _tangent(field: integrate.Field, mesh: integrate.Mesh, p, left, right):
    """Differentiate an RK4 step with linear interpolation of the added forcing."""
    nx, nu = len(field.states), len(field.supplied)
    x = ca.SX.sym("x", nx)
    u = ca.SX.sym("u", nu)
    a, b = ca.SX.sym("a", nx), ca.SX.sym("b", nx)
    v, h = ca.SX.sym("v", nu), ca.SX.sym("h")
    theta = ca.SX.sym("p", field.count)
    aug = ca.Function(
        "local", [x, ca.vertcat(u, a), theta], [field.rhs(x, u, theta) + a]
    )
    step = flow_solve._step(aug, integrate.FINE, False, False)
    zero = ca.SX.zeros(nx)
    end, _ = step(x, zero, 0, h, ca.vertcat(u, a), ca.vertcat(v, b), p)
    jac = ca.jacobian(end, ca.vertcat(x, a, b))
    fn = ca.Function(
        "transfer",
        [x, u, v, h],
        [
            ca.substitute(
                ca.vertcat(end, ca.vec(ca.densify(jac))),
                ca.vertcat(a, b),
                ca.vertcat(zero, zero),
            )
        ],
    )
    g = mesh.batch
    raw = np.asarray(fn(left, g.left, g.right, g.delta[None, :]))
    if not np.isfinite(raw).all() or not np.allclose(
        raw[:nx], right, rtol=1e-9, atol=1e-10
    ):
        raise ArithmeticError("Unreliable local response derivatives")
    return np.split(raw[nx:].T.reshape(-1, 3 * nx, nx).transpose(0, 2, 1), 3, axis=2)


@dataclass(frozen=True)
class Trace:
    """All columns use the same equal-design, equal-output fitting units."""

    field: integrate.Field
    coords: dict[str, np.ndarray]
    maps: tuple[np.ndarray, ...]
    reset: np.ndarray
    weights: np.ndarray
    order: np.ndarray
    panel: Panel

    def project(self, target: str, values: np.ndarray) -> np.ndarray:
        """Propagate all probe shapes together, resetting once per schedule.

        Values are on the two ends of each interval. A linear interpolation
        of the correction is used only for ranking, never in the ODE refit.
        """
        site = self.field.states.index(target)
        ny = self.weights.shape[1]
        n, k = len(self.reset), values.shape[1]
        if len(values) != 2 * n or not np.isfinite(values).all():
            raise ValueError("Expected aligned finite correction values")
        carry, left, right = self.maps
        state = np.zeros((len(self.field.states), k))
        result = np.empty((n, ny, k))
        for i in range(n):
            if self.reset[i]:
                state.fill(0.0)
            state = (
                carry[i] @ state
                + left[i, :, site, None] * values[i]
                + right[i, :, site, None] * values[i + n]
            )
            result[i] = state[:ny]
        if not np.isfinite(result).all():
            raise ArithmeticError("Unbounded projected response")
        return (result * self.weights[:, :, None])[self.order].reshape(-1, k)

    def axis(self, key: str) -> dict | None:
        """Normalize each varying driver on the incumbent fitting rollouts only."""
        c = self.coords[key]
        low, high = float(c.min()), float(c.max())
        if high - low <= 1e-9 * max(1.0, abs(low), abs(high)):
            return None
        return {"name": key, "center": (low + high) / 2, "scale": (high - low) / 2}

    def levels(self, axis: dict) -> np.ndarray:
        return np.tanh((self.coords[axis["name"]] - axis["center"]) / axis["scale"])


def trace(field: integrate.Field, data: integrate.Data, point: np.ndarray) -> Trace:
    """Compute separate tangents for nuisance refits and for rate corrections."""
    groups = designs(data)
    if len(groups) < 3:
        raise ValueError("Need three distinct designs")
    mesh = data.mesh
    batch = mesh.batch
    ny = len(mesh.unit)
    sim = integrate.Integrator(field, mesh, integrate.FINE, tangent=True)
    right, slope = sim.run(point)
    if not np.isfinite(right).all() or not np.isfinite(slope).all():
        raise ArithmeticError("Unusable incumbent sensitivities")
    left = np.roll(right, 1, axis=1)
    reset = batch.reset.astype(bool)
    left[:, reset] = 0
    left[:ny, reset] = batch.initials
    coords = np.vstack(
        (
            field.values(np.hstack((left, right)), point),
            np.hstack((batch.left, batch.right)),
        )
    )
    names = field.states + field.supplied
    pieces = list(_slices(batch.sizes))
    order, sizes = [], []
    w = np.zeros((len(reset), ny))
    for indices in groups:
        sizes.append(int(ny * sum(batch.sizes[j] for j in indices)))
        for j in indices:
            r = pieces[j]
            order.extend(range(r.start, r.stop))
            w[r] = mesh.weight / np.sqrt(ny * len(indices) * batch.sizes[j])
    order = np.asarray(order)
    residual = ((data.reference - right[:ny]).T * w)[order].ravel()
    refit = (slope[:ny].transpose(1, 0, 2) * w[:, :, None])[order]
    panel = Panel(residual, tuple(sizes), refit.reshape(-1, field.count))
    return Trace(
        field,
        dict(zip(names, coords, strict=True)),
        tuple(_tangent(field, mesh, point, left, right)),
        reset,
        w,
        order,
        panel,
    )


def compress(panel: Panel, projection: np.ndarray):
    """Per-design QR preserves all local residual norms, including the intercept.

    Keep the response in the factorization to retain the irreducible residual
    orthogonal to every parameter and forcing direction.
    """
    values = np.column_stack((panel.residual, panel.refit, projection))
    pieces, groups = [], []
    for i, sl in enumerate(_slices(panel.sizes)):
        r = np.linalg.qr(values[sl], mode="r")
        pieces.append(r)
        groups.extend([i] * len(r))
    a = np.vstack(pieces)
    j = panel.refit.shape[1] + 1
    return a[:, 0], a[:, 1:j], np.asarray(groups), a[:, j:]
