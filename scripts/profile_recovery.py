"""Profile a jointly affine parameter block on training trajectories only."""

from __future__ import annotations

import ast

import numpy as np
from scipy.optimize import minimize

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import fit_contrasts, response_shape
from scripts import conditional_coefficients as affine


def exponential_coordinates(spec: dict, active: list[str]) -> list[str]:
    """Recognize exp(parameter) in any equation, regardless of spelling."""
    parser = RestrictedParser()
    keys = set()
    for name, expr in spec["formula"]["equations"].items():
        for node in ast.walk(parser.parse(expr, location=name).tree):
            if (
                isinstance(node, ast.Call)
                and node.func.id == "exp"
                and isinstance(node.args[0], ast.Name)
            ):
                keys.add(node.args[0].id)
    return sorted(keys.intersection(active))


def _project(
    a: np.ndarray,
    rhs: np.ndarray,
    g: np.ndarray,
    floor: np.ndarray,
    initial: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Convex projection onto sampled domain halfspaces by constraint exchange."""
    z = initial
    cuts = np.array([], dtype=int)

    # A is a small positive definite matrix after whitening.
    def loss(x):
        return (0.5 * a @ x - rhs) @ x, a @ x - rhs

    calls = 0
    for turn in range(20):
        result = minimize(
            loss,
            z,
            method="SLSQP",
            jac=True,
            constraints=(
                {
                    "type": "ineq",
                    "fun": lambda x, cuts=cuts: g[cuts] @ x - floor[cuts],
                    "jac": lambda x, cuts=cuts: g[cuts],
                },
            )
            if len(cuts)
            else (),
            options={"maxiter": 300, "ftol": 1e-12},
        )
        calls += result.nfev
        if not result.success:
            raise ArithmeticError(f"Unsettled domain projection: {result.message}")
        z = result.x
        short = floor - g @ z
        if np.max(short) <= 1e-8:
            return z, {"calls": int(calls), "cuts": len(cuts), "turns": turn + 1}
        worst = np.argsort(-short, kind="stable")[:12]
        cuts = np.union1d(cuts, worst[short[worst] > 1e-8])
    raise ArithmeticError("Domain projection exhausted")


class Profile:
    """Hold nonlinear coordinates fixed for each conditional solve."""

    def __init__(self, engine, *, require_affine=True):
        self.e = engine
        self.active = [k for k, f in zip(engine.keys, engine.free, strict=True) if f]
        self.names = affine.choose(engine.spec, self.active)
        if require_affine and not self.names:
            raise ValueError("No jointly affine gains")
        self.rates = exponential_coordinates(engine.spec, self.active)
        self.ids = [engine.keys.index(k) for k in self.names]
        self.lengths = [len(r.time) for r in engine.rows]
        self.slices = [
            slice(int(i), int(i + n))
            for i, n in zip(
                np.cumsum([0, *self.lengths[:-1]]), self.lengths, strict=True
            )
        ]
        # The observed schedule and actual training responses define the weights.
        curves = [
            {
                "trajectory_id": r.trajectory_id,
                "time": r.time,
                "observed": r.targets,
                "predicted": r.targets,
            }
            for r in engine.rows
        ]
        self.contrasts = fit_contrasts.assess(
            engine.contract, engine.train, curves, engine.scales
        )
        self.shape = response_shape.operator(engine, {"contrasts": self.contrasts})
        self.scale = engine.scale[:, None]
        self.floor = np.zeros_like(engine.obs)
        for j, name in enumerate(engine.names):
            offset = engine.spec["evidence"].get("offsets", {}).get(name)
            if offset:
                self.floor[j] = np.concatenate(
                    [r.auxiliaries[offset] for r in engine.rows]
                )
        # Only reserve space where the measurements are themselves interior.
        self.floor += np.clip((engine.obs - self.floor) * 0.1, 0, 0.02 * self.scale)
        self.calls = 0

    def error(self, x):
        self.calls += 1
        p = np.concatenate([y for y, _ in self.e.model.run(self.e.records, x)], axis=1)
        return (p - self.e.obs) / self.scale

    def design(self, point):
        """Compute exact response columns by finite displacements."""
        x = self.e.vector(point)
        initial = self.error(x)
        columns = []
        for i in self.ids:
            dx = max(1.0, abs(x[i]))
            y = x.copy()
            y[i] += dx
            columns.append((self.error(y) - initial) / dx)
        result = np.stack([initial, *columns], axis=-1)
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite design")
        return result

    def matrix(self, design):
        pieces = []
        for region in self.slices:
            error = design[:, region.start + 1 : region.stop]
            pieces.append(
                error.reshape(-1, error.shape[-1])
                / np.sqrt(error[:, :, 0].size * len(self.slices))
            )
        if self.shape is not None:
            diff = self.shape(design)
            pieces.append(diff / np.sqrt(len(diff)))
        return np.vstack(pieces)

    def solve(self, point, *, second=False, constraints=None):
        """Whiten the design and solve from either supplied or displaced gains."""
        before = self.calls
        design = self.design(point)
        mat = self.matrix(design)
        b, d = mat[:, 0], mat[:, 1:]
        _, s, v = np.linalg.svd(d, full_matrices=False)
        if not len(s) or s[0] <= 0:
            raise ArithmeticError("Empty design")
        # Regularize cancellation between coincident or nearly coincident lags.
        ridge = 1e-7 * s[0]
        transform = v.T / np.hypot(s, ridge)
        basis = d @ transform
        full = design.reshape(-1, len(self.names) + 1)
        slack = ((self.floor - self.e.obs) / self.scale).ravel() - full[:, 0]
        g = full[:, 1:] @ transform
        rhs = -basis.T @ b
        start = (
            np.zeros_like(rhs)
            if not second
            else 0.5 * rhs + 0.01 * np.cos(np.arange(len(rhs)))
        )
        if constraints is not None:
            rows, floors = constraints
            if len(rows):
                g = np.vstack([g, rows @ transform])
                slack = np.r_[slack, floors]
        z, info = _project(np.eye(len(rhs)), rhs, g, slack, start)
        delta = transform @ z
        x = self.e.vector(point)
        x[self.ids] += delta
        direct = self.error(x)
        if not np.allclose(
            direct.ravel(), full[:, 0] + g[: len(full)] @ z, atol=2e-8, rtol=1e-7
        ):
            raise ArithmeticError("Conditional basis differs on replay")
        return info | {
            "parameters": dict(zip(self.e.keys, x.tolist(), strict=True)),
            "start": start.tolist(),
            "nmse": float(
                np.mean(
                    [np.mean(direct[:, r.start + 1 : r.stop] ** 2) for r in self.slices]
                )
            ),
            "objective": float(
                np.sum((b + basis @ z) ** 2) + ridge**2 * (delta @ delta)
            ),
            "rollouts": self.calls - before,
            "affine": self.names,
        }
