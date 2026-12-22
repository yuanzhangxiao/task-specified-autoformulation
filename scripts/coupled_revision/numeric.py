"""Full nonlinear rollout and forward derivatives of a bounded coefficient block."""

from __future__ import annotations

from dataclasses import dataclass, replace

import casadi as ca
import numpy as np

from scripts.shape_screen import flow

from . import system


def bundle(team: system.System, model: dict) -> flow.Law:
    """Compile a trusted schedule with all retained edits inside the vector field."""
    team.check(model)
    return replace(
        team.law,
        core=system.field(team.law, model["terms"]),
        point=np.asarray(model["point"], float),
        free=[],
    )


def integrate(core, x, left, right, p, e0, e1, h):
    middle = (left + right) / 2
    mid = (e0 + e1) / 2
    k1 = core(x, left, p, e0)[0]
    k2 = core(x + h * k1 / 2, middle, p, mid)[0]
    k3 = core(x + h * k2 / 2, middle, p, mid)[0]
    k4 = core(x + h * k3, right, p, e1)[0]
    return x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def _compile(law: flow.Law, coords: list[int], steps: np.ndarray, values_only: bool):
    """Differentiate a discrete RK4 substep and the readout, including resets."""
    core = law.core
    x, left = system.args(core)
    n = x.numel()
    k = 0 if values_only else len(coords)
    state = ca.SX.sym("carry", n * (1 + k))
    new = ca.SX.sym("start", n)
    reset = ca.SX.sym("reset")
    h = ca.SX.sym("dt")
    right = ca.SX.sym("right", left.numel())
    z = ca.SX.sym("z", len(coords))
    p = ca.SX(law.point)
    if coords:
        p[coords] += ca.SX(steps) * z
    e = ca.SX.zeros(len(law.ports))
    end = integrate(core, x, left, right, p, e, e, h)
    _, y, levels = core(x, right, p, e)

    def chain(expr, carry):
        if k:
            jac = ca.jacobian(expr, x) @ ca.reshape(carry[n:], n, k) + ca.jacobian(
                expr, z
            )
            expr = ca.vertcat(expr, ca.vec(jac))
        return ca.substitute(expr, x, carry[:n])

    nxt = ca.if_else(reset, ca.vertcat(new, ca.SX.zeros(n * k)), chain(end, state))
    data = chain(y, nxt)
    if not k:
        data = ca.vertcat(data, ca.substitute(levels, x, nxt[:n]))
    return ca.Function("advance", [state, new, reset, h, left, right, z], [nxt, data])


@dataclass(frozen=True)
class Forecast:
    y: np.ndarray
    levels: np.ndarray
    minimum: np.ndarray  # output minima over integration steps, including t0
    low: np.ndarray  # level minima in model coordinates
    high: np.ndarray


class Engine:
    """Reuse one compiled rollout over an immutable event grid in every solver call."""

    def __init__(
        self,
        law: flow.Law,
        parts: int,
        coords: list[int] | None = None,
        steps: np.ndarray | None = None,
        *,
        values_only: bool = False,
    ):
        self.coords = coords or []
        self.k = len(self.coords)
        steps = np.asarray(steps if steps is not None else [], float)
        if (
            steps.shape != (self.k,)
            or not np.isfinite(steps).all()
            or np.any(steps <= 0)
            or len(set(self.coords)) != self.k
            or any(not 0 <= j < len(law.point) for j in self.coords)
        ):
            raise ValueError("Invalid coefficient block")
        self.law, self.parts, self.steps, self.values_only = (
            law,
            parts,
            steps,
            values_only,
        )
        self.forward = None
        step = _compile(law, self.coords, steps, values_only)
        grid, self.sizes = flow._mesh(law, parts)
        self.ny = len(law.targets)
        n = grid[0].shape[1]
        keep = np.zeros(n, bool)
        pos = 0
        for count in self.sizes:
            stop = pos + (count - 1) * parts + 1
            keep[pos:stop:parts] = True
            pos = stop
        length = min(n, 2048)
        self.blocks = []
        for i in range(0, n, length):
            size = min(length, n - i)
            columns = [
                ca.DM(
                    v[:, i : i + size]
                    if size == length
                    else np.pad(
                        v[:, i : i + size], ((0, 0), (0, length - size)), mode="edge"
                    )
                )
                for v in grid
            ]
            self.blocks.append((columns, size, keep[i : i + size]))
        carry = ca.MX.sym("carry", step.size1_in(0))
        z = ca.MX.sym("z", self.k)
        vectors = [ca.MX.sym(f"v{i}", v.shape[0], length) for i, v in enumerate(grid)]
        out, data = step.mapaccum(length)(carry, *vectors, z)
        self.fn = ca.Function(
            "run", [carry, *vectors, z], [ca.densify(out[:, -1]), ca.densify(data)]
        )
        self.calls = 0
        self.jacobian_errors = 0

    def __call__(self, z=None):
        z = np.zeros(self.k) if z is None else np.asarray(z, float)
        if (
            z.shape != (self.k,)
            or not np.isfinite(z).all()
            or np.any(abs(z) > 1.00000001)
        ):
            raise ArithmeticError("Outside the trust region")
        self.calls += 1
        try:
            return self._run(z)
        except flow.UndefinedTangent:
            if self.forward is None:
                self.forward = Engine(
                    self.law, self.parts, self.coords, self.steps, values_only=True
                )
            return slopes(lambda v: self.forward(v).y, z)

    def _run(self, z):
        tangent = self.k and not self.values_only
        carry = ca.DM.zeros(self.fn.size1_in(0))
        chunks = []
        low = []
        high = []
        dz = ca.DM(z)
        for data, n, keep in self.blocks:
            carry, raw = self.fn(carry, *data, dz)
            chunk = raw.full().T[:n]
            if not np.isfinite(chunk).all():
                if tangent and np.isfinite(chunk[:, : self.ny]).all():
                    self.jacobian_errors += 1
                    raise flow.UndefinedTangent("Singular forecast sensitivity")
                raise ArithmeticError("Nonfinite forecast")
            chunks.append(chunk[keep])
            if not tangent:
                low.append(chunk.min(axis=0))
                high.append(chunk.max(axis=0))
        result = np.vstack(chunks)
        y = result[:, : self.ny]
        other = result[:, self.ny :]
        if tangent:
            return y, other.reshape(len(y), self.k, self.ny).transpose(0, 2, 1)
        minimum = np.min(low, axis=0)
        return Forecast(
            y,
            other,
            minimum[: self.ny],
            minimum[self.ny :],
            np.max(high, axis=0)[self.ny :],
        )


def slopes(evaluate, z):
    """Test differences at two scales, checking both sides where possible."""
    y = evaluate(z)
    columns = []
    for i, v in enumerate(z):
        sides = [d for d in (-1, 1) if abs(v + 1e-5 * d) <= 1]
        values = []
        for h in (1e-5, 5e-6):
            for d in sides:
                x = z.copy()
                x[i] += d * h
                values.append((evaluate(x) - y) / (d * h))
        best = np.mean(values[-len(sides) :], axis=0)
        tol = 1e-3 * np.maximum(1.0, np.max(abs(best), axis=0))
        if not np.isfinite(best).all() or np.any(abs(np.stack(values) - best) > tol):
            raise ArithmeticError("Forecast sensitivities disagree")
        columns.append(best)
    return y, np.stack(columns, axis=-1)


def replay(team: system.System, model: dict, parts: int) -> Forecast:
    return Engine(bundle(team, model), parts)()
