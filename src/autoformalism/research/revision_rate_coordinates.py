"""Resolution controls for a scalar relaxation with additive input gains."""

from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.revision_search import ResponseObjective


@dataclass(frozen=True)
class Rate:
    """For x' = exp(r)/T * (S - x) + sum(g_j u_j), use k=exp(r)/T."""

    index: int
    scale: float
    gains: tuple[int, ...]
    maximum: float

    def value(self, point: np.ndarray) -> float:
        return float(np.exp(point[self.index]) / self.scale)

    def change(self, x: np.ndarray, rate: float) -> np.ndarray:
        """Preserve each g/k in physical coordinates when changing k."""
        result = x.copy()
        result[list(self.gains)] *= rate / self.value(x)
        result[self.index] = np.log(rate * self.scale)
        return result

    def encode(self, point: np.ndarray) -> np.ndarray:
        result = point.copy()
        result[list(self.gains)] /= self.value(point)
        return result

    def decode(self, z: np.ndarray) -> np.ndarray:
        result = z.copy()
        result[list(self.gains)] *= self.value(z)
        return result


def _names(term: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(term) if isinstance(n, ast.Name)}


def identify(obj: ResponseObjective) -> Rate:
    """Check the restricted formula instead of assuming rate parameter names."""
    e = obj.engine
    revision = e.spec["revision"]
    name = revision["target"]
    if (
        name != revision["equation"]
        or e.graph["variable_types"][name] != "differential"
    ):
        raise ValueError("Expected a revised state equation")
    parser = RestrictedParser()
    eq = parser.parse(e.formula["equations"][name], location=name).tree.body
    gains = []
    while isinstance(eq, ast.BinOp) and isinstance(eq.op, ast.Add):
        term = eq.right
        if not (
            isinstance(term, ast.BinOp)
            and isinstance(term.op, ast.Mult)
            and isinstance(term.left, ast.Name)
            and term.left.id in revision["free"]
            and not _names(term.right).intersection([name, *e.keys])
        ):
            raise ValueError("Unsupported additive gain")
        gains.append(term.left.id)
        eq = eq.left
    match eq:
        case ast.BinOp(
            ast.BinOp(
                ast.Call(ast.Name("exp"), [ast.Name(key)], []),
                ast.Div(),
                ast.Constant(scale),
            ),
            ast.Mult(),
            ast.BinOp(signal, ast.Sub(), ast.Name(state)),
        ) if (
            state == name and key in e.keys and scale > 0 and name not in _names(signal)
        ):
            pass
        case _:
            raise ValueError("Expected explicit relaxation")
    params = {key, *gains}
    if (
        not gains
        or len(params) != 1 + len(gains)
        or _names(signal) & params
        or not params <= set(e.keys)
        or not all(e.free[e.keys.index(p)] for p in params)
        or any(
            parser.parse(expr, location=n).symbols & params
            for formulas in (e.formula["equations"], e.formula["initializers"])
            for n, expr in formulas.items()
            if formulas is not e.formula["equations"] or n != name
        )
    ):
        raise ValueError("Expected exclusive active relaxation and gain coordinates")
    dt = max(float(max(np.diff(r.time))) for r in e.rows)
    # Resolve this rate on the current search grid.
    # h*k <= 1 for this diagonal term does not bound all coupled modes.
    return Rate(
        e.keys.index(key),
        scale,
        tuple(map(e.keys.index, reversed(gains))),
        e.substeps / dt,
    )


def coupling(obj: ResponseObjective, rate: Rate, point: np.ndarray) -> dict:
    """Compare local sensitivities at a fixed fine mesh with other coordinates fixed."""
    e = obj.engine
    model = solver._Rollout(e.graph, e.formula, e.names, 16)
    records = [model.record(r) for r in e.rows]

    def residual(x):
        y = model.run(records, x)
        errors = solver._residual(y, e.obs, e.scale)
        return obj.residual(errors, True) / np.sqrt(e.obs.size)

    def loss(x):
        r = residual(x)
        return float(r @ r)

    def column(i, j, step):
        def trial(h):
            x = point.copy()
            x[rate.index] += i * h
            x[list(rate.gains)] *= np.exp(j * h)
            return residual(x)

        return (trial(step) - trial(-step)) / (2 * step)

    cols = []
    for step in (1e-4, 5e-5):
        a = column(1, 0, step)
        b = column(0, 1, step)
        na, nb = map(np.linalg.norm, (a, b))
        cols.append(
            {
                "step": step,
                "cosine": float(a @ b / (na * nb)) if min(na, nb) > 1e-12 else None,
                "rate_norm": float(na),
                "gain_norm": float(nb),
                "joint_norm": float(np.linalg.norm(a + b)),
            }
        )
    trial = rate.change(point, rate.maximum)
    fixed = point.copy()
    fixed[rate.index] = trial[rate.index]
    return {
        "rate": rate.value(point),
        "columns": cols,
        "loss": loss(point),
        "limit": rate.maximum,
        "at_limit_fixed_ratio": loss(trial),
        "at_limit_fixed_gain": loss(fixed),
    }
