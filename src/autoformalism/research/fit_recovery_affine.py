"""Conditional projection of unbounded affine coefficients for staged RK4 fits."""

from __future__ import annotations

import ast
from copy import copy

import numpy as np
from scipy.optimize import least_squares

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.fit_recovery_search import _tangent
from autoformalism.research.staged_fit_search import Search, weights


def _partition(e: Search) -> tuple[np.ndarray, np.ndarray] | None:
    """Certify joint affinity in all states and free non-rate coefficients.

    Initial states enter this proof as variables too. Affine composition
    through the initializer DAG, algebraic DAG and RK4 stages then preserves
    the property, for each fixed forcing sequence and fixed log rates.
    """
    parser = RestrictedParser()
    expressions = [
        parser.parse(text, location=f"{field}.{key}").tree.body
        for field in ("equations", "initializers")
        for key, text in e.formula[field].items()
    ]
    rates = set()
    for expr in expressions:
        for n in ast.walk(expr):
            if isinstance(n, ast.Call):
                if not (
                    isinstance(n.func, ast.Name)
                    and n.func.id == "exp"
                    and len(n.args) == 1
                    and isinstance(n.args[0], ast.Name)
                    and n.args[0].id in e.keys
                ):
                    return None
                rates.add(n.args[0].id)
    outer = np.array([key in rates for key in e.keys], dtype=bool) & e.free
    gains = e.free & ~outer
    if not gains.any() or not outer.any():
        return None
    dependent = set(e.graph["variable_types"]) | {f"state0_{k}" for k in e.model.states}
    dependent.update(k for k, keep in zip(e.keys, gains, strict=True) if keep)

    def degree(n: ast.expr) -> int:
        if isinstance(n, (ast.Constant, ast.Call)):
            return 0
        if isinstance(n, ast.Name):
            return int(n.id in dependent)
        if isinstance(n, ast.UnaryOp):
            return degree(n.operand)
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, (ast.Add, ast.Sub)):
                return max(degree(n.left), degree(n.right))
            if isinstance(n.op, ast.Mult):
                return degree(n.left) + degree(n.right)
        return 2

    return (gains, outer) if all(degree(n) <= 1 for n in expressions) else None


class _Profile:
    """Minimize the same pooled residual and separately qualify checkpoints."""

    def __init__(self, e: Search, x: np.ndarray, gains, outer, budget: int):
        self.engine, self.origin = e, x
        self.gains, self.outer = gains, outer
        basis = copy(e)
        basis.free = gains
        self.tangent = _tangent(basis)
        self.fine = copy(e)
        self.fine.set_resolution(2 * e.substeps)
        self.scale = weights(e.rows, e.names, [], []) / e.scale[:, None]
        self.budget = budget
        self.calls = self.failures = self.jacobians = self.replays = 0
        self.qualified = self.rejected = self.backoffs = 0
        self.gap = None
        self.initial = self.best = self.best_call = self.loss = self.fine_loss = None
        self.points = {}

    def charge(self) -> None:
        if self.calls >= self.budget:
            raise TimeoutError
        self.calls += 1

    def run(self, engine: Search, x: np.ndarray):
        self.charge()
        values = engine.model.run(engine.records, x)
        y = np.concatenate([v for v, _ in values], axis=1)
        return y, ((y - engine.obs) * self.scale).ravel(), engine._admissible(values)

    def qualify(self, x: np.ndarray, approximation: np.ndarray | None = None):
        """Check the original equations and a doubled grid at identical parameters."""
        y, residual, admissible = self.run(self.engine, x)
        if approximation is not None and not np.allclose(
            approximation, residual, atol=1e-9, rtol=1e-9
        ):
            raise ArithmeticError("Affine prediction disagrees with actual rollout")
        loss = float(np.mean(residual**2))
        if approximation is None:
            self.initial = loss
        if self.calls >= self.budget:
            raise TimeoutError
        self.replays += 1
        fine, r, acceptable = self.run(self.fine, x)
        finer = float(np.mean(r**2))
        gap = float(np.max(abs(y - fine) / self.engine.scale[:, None]))
        safe = (
            admissible
            and acceptable
            and gap <= 1e-3
            and abs(loss - finer) <= 0.0025 * loss + 1e-10
        )
        if safe:
            self.qualified += 1
            if self.loss is None or loss <= self.loss:
                self.best, self.best_call = x.copy(), self.calls
                self.loss, self.fine_loss, self.gap = loss, finer, gap
        else:
            self.rejected += 1
        return residual, {
            "objective": loss,
            "fine_objective": finer,
            "grid_gap": gap,
            "eligible": bool(safe),
        }

    def project(self, rates: np.ndarray):
        """Use the exact gain Jacobian as a design matrix for this rate vector."""
        x = self.origin.copy()
        x[self.outer], x[self.gains] = rates, 0.0
        _, offset, _ = self.run(self.engine, x)
        self.charge()
        self.jacobians += 1
        J = (self.tangent(x) * self.scale[..., None]).reshape(offset.size, -1)
        norms = np.linalg.norm(J, axis=0)
        if not np.isfinite(norms).all() or not np.all(norms > 0):
            raise ArithmeticError("Unavailable gain derivatives")
        q, _, rank, _ = np.linalg.lstsq(J / norms, -offset, rcond=None)
        if rank != len(norms) or not np.isfinite(q).all():
            raise ArithmeticError("Unresolved gain block")
        x[self.gains] = q / norms
        return x, offset + J @ x[self.gains]

    def residual(self, rates: np.ndarray) -> np.ndarray:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                x, estimate = self.project(rates)
                r, info = self.qualify(x, estimate)
                self.points[tuple(rates)] = (x, info)
                return r
        except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
            self.failures += 1
            return np.full(self.engine.obs.size, 1e10)

    def jacobian(self, rates: np.ndarray) -> np.ndarray:
        """Difference the complete projection, including the refitted gains."""
        if tuple(rates) not in self.points:
            raise ArithmeticError("No resolved projected residual")
        columns = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for d in np.diag(np.maximum(1.0, abs(rates)) * 1e-6):
                _, plus = self.project(rates + d)
                _, minus = self.project(rates - d)
                columns.append((plus - minus) / max(d * 2))
        return np.column_stack(columns)

    def backoff(self, terminal: np.ndarray) -> None:
        """Try a few interpolated log rates. These probes cannot certify a stop."""
        if self.best is None:
            return
        lo, hi = self.best[self.outer], terminal[self.outer]
        for _ in range(8):
            if self.budget - self.calls < 4 or np.array_equal(lo, hi):
                break
            mid = (lo + hi) / 2
            self.backoffs += 1
            self.residual(mid)
            point = self.points.get(tuple(mid))
            if point is not None and point[1]["eligible"]:
                lo = mid
            else:
                hi = mid


def optional(e: Search, parameters: dict, *, budget: int) -> dict | None:
    """Project certified conditional gains. Unsupported formulas return None."""
    partition = _partition(e)
    if partition is None or e.substeps >= 64:
        return None
    if type(budget) is not int or budget < 1 or set(parameters) != set(e.keys):
        raise ValueError("Expected declared coordinates and a positive integer budget")
    x = e.vector(parameters)
    if not np.isfinite(x).all() or np.any(x[~e.free] != e.start[~e.free]):
        raise ValueError("Invalid or changed fixed parameters")
    gains, outer = partition
    model = _Profile(e, x, gains, outer, budget)
    success = False
    terminal = optimality = None
    diagnostics = {}
    try:
        model.qualify(x)
        fit = least_squares(
            model.residual, x[outer], jac=model.jacobian, max_nfev=budget + 1
        )
        terminal, diagnostics = model.points[tuple(fit.x)]
        optimality = float(fit.optimality) if np.isfinite(fit.optimality) else None
        success = bool(fit.success and diagnostics["eligible"])
        stop = str(fit.message) if success else "unqualified_terminal"
        if not diagnostics["eligible"]:
            model.backoff(terminal)
    except TimeoutError:
        stop = "budget"
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
        model.failures += 1
        stop = "numerical_failure"

    def pack(point):
        return None if point is None else dict(zip(e.keys, point.tolist(), strict=True))

    return {
        "parameters": pack(model.best),
        "objective": model.loss,
        "terminal": pack(terminal),
        "terminal_matches": bool(success and np.array_equal(model.best, terminal)),
        "success": success,
        "stop": stop,
        "calls": model.calls,
        "jacobians": model.jacobians,
        "failures": model.failures,
        "progress": {
            "initial_objective": model.initial,
            "best_call": model.best_call,
            "fine_objective": model.fine_loss,
            "best_grid_gap": model.gap,
            "backoff_probes": model.backoffs,
            "feasible_evaluations": model.qualified,
            "resolution_or_domain_rejections": model.rejected,
            "fine_replays_in_calls": model.replays,
            "terminal_objective": diagnostics.get("objective"),
            "terminal_check": diagnostics,
            "optimality": optimality,
        },
    }
