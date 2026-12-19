"""One-sided derivative bounds with unrestricted coefficients.

Each pass encloses every stage of any subdivision of classical RK4 under
linearly interpolated forcing. It starts with no state or parameter limits.
Signs of nonlinear fluxes can still bound the cumulative change of a state.
Passing the resulting enclosures back through the same equations can establish
that another flux is inactive. No latent positivity assumption is needed.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import reduce
from graphlib import TopologicalSorter
from math import inf

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _DIVISION_EPSILON
from autoformalism.research import trajectory_function_fitting as solver

Interval = tuple[np.ndarray | float, np.ndarray | float]
ANY = (-inf, inf)


def _out(lo, hi) -> Interval:
    """Round basic arithmetic outwards and abandon indeterminate intervals."""
    bad = np.isnan(lo) | np.isnan(hi) | (lo > hi)
    return (
        np.where(bad, -inf, np.nextafter(lo, -inf)),
        np.where(bad, inf, np.nextafter(hi, inf)),
    )


def _product(x: Interval, y: Interval) -> Interval:
    # Zero times an unbounded but finite quantity is identically zero.
    ends = [np.where((a == 0) | (b == 0), 0.0, a * b) for a in x for b in y]
    lo, hi = _out(reduce(np.minimum, ends), reduce(np.maximum, ends))
    # Preserve proved signs exactly. A single artificial negative subnormal
    # would turn the next multiplication by [0, infinity] into an open range.
    positive = ((x[0] >= 0) & (y[0] >= 0)) | ((x[1] <= 0) & (y[1] <= 0))
    negative = ((x[0] >= 0) & (y[1] <= 0)) | ((x[1] <= 0) & (y[0] >= 0))
    return np.where(positive, np.maximum(lo, 0), lo), np.where(
        negative, np.minimum(hi, 0), hi
    )


def _range(node: ast.expr, env: dict[str, Interval]) -> Interval:
    """Interpret a validated expression. Unknown subexpressions stay free."""
    if isinstance(node, ast.Name):
        return env.get(node.id, ANY)
    if isinstance(node, ast.Constant):
        return float(node.value), float(node.value)
    if isinstance(node, ast.UnaryOp):
        a, b = _range(node.operand, env)
        return (-b, -a) if isinstance(node.op, ast.USub) else (a, b)
    if isinstance(node, ast.BinOp):
        a, b = _range(node.left, env)
        c, d = _range(node.right, env)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if isinstance(node.op, ast.Add):
                c, d = -d, -c
            lo, hi = _out(a - d, b - c)
            # Preserve exact cancellation of identical finite endpoints.
            return (
                np.where(np.isfinite(a) & (a == d), 0, lo),
                np.where(np.isfinite(b) & (b == c), 0, hi),
            )
        if isinstance(node.op, ast.Mult):
            return _product((a, b), (c, d))
        if isinstance(node.op, ast.Div) and np.all(
            (c >= _DIVISION_EPSILON) | (d <= -_DIVISION_EPSILON)
        ):
            return _product((a, b), _out(1 / d, 1 / c))
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and node.right.value % 2 == 0
        ):
            return 0.0, inf
    if isinstance(node, ast.Call):
        op = node.func.id
        if op in {"sqrt", "abs", "exp", "softplus", "sigmoid"}:
            return 0.0, inf
        if op in {"min", "max"}:
            combine = np.minimum if op == "min" else np.maximum
            args = [_range(child, env) for child in node.args]
            return tuple(reduce(combine, edge) for edge in zip(*args, strict=True))
    return ANY


def _accumulate(start: float, times: np.ndarray, rate) -> np.ndarray:
    """Upper bound at every internal stage, even before an interval ends."""
    dt = np.nextafter(np.diff(times), inf)
    increments = dt * np.maximum(rate, 0.0)
    # Positive summands only. Allow for accumulation, including subnormals.
    margin = 8 * len(dt) * np.finfo(float).eps
    if margin >= 0.5:
        return np.full_like(dt, inf)
    total = np.cumsum(np.nextafter(increments, inf)) / (1 - margin)
    # Preserve exact inactivity at a threshold when all rates are nonpositive.
    stationary = np.logical_and.accumulate(np.broadcast_to(rate <= 0, dt.shape))
    return np.where(
        stationary, start, np.nextafter(start + np.nextafter(total, inf), inf)
    )


def _event(row, trees, rules, algebraic, scales) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(row.time)
    signals = row.inputs | row.auxiliaries | {"t": t}
    supplied = {
        k: (np.minimum(x[:-1], x[1:]), np.maximum(x[:-1], x[1:]))
        for k, x in signals.items()
    } | {k: (v, v) for k, v in row.covariates.items()}
    readings = row.covariates | {k: x[0] for k, x in (signals | row.targets).items()}
    starts = {
        k: readings[r["channel"]]
        for k, r in rules.items()
        if r["mode"] == "observed_initial"
    }
    limits = {}
    # Jacobi passes. Any finite number gives a valid outer approximation.
    for _ in range(min(3, len(starts))):
        env = supplied | limits
        for k in algebraic:
            env[k] = _range(trees[k], env)
        for k, start in starts.items():
            a, b = _range(trees[k], env)
            limits[k] = -_accumulate(-start, t, -a), _accumulate(start, t, b)
    error = np.zeros((len(scales), len(t) - 1))
    for j, (k, scale) in enumerate(scales.items()):
        lo, hi = limits.get(k, ANY)
        obs = np.asarray(row.targets[k][1:])
        violation = np.maximum(lo - obs, obs - hi)
        # A finite budget for floating-point comparison, not a proof of rounding.
        padding = 1e-10 * (1 + abs(obs))
        values = np.maximum(violation - padding, 0.0) / scale
        error[j] = np.where(np.isfinite(values), values, 0.0)
    return t, error


def _correlated(t: np.ndarray, d: np.ndarray, length: float) -> float:
    """Cauchy lower bound on e'R^-1 e when |e| >= d, with R exponential."""
    squared = np.sum(d * d, axis=1)
    if not length:
        return float(np.sum(squared))
    # d'R d via an O(n) recurrence. The signs of e may differ.
    rho = np.exp(-np.diff(t[1:]) / (length * (t[-1] - t[0])))
    running = d[:, 0]
    quad = squared.copy()
    for r, x in zip(rho, d[:, 1:].T, strict=True):
        previous = r * running
        quad += 2 * x * previous
        running = x + previous
    lower = np.divide(squared**2, quad, out=np.zeros_like(quad), where=quad > 0)
    return float(np.sum(np.maximum(lower, d.max(axis=1) ** 2)))


@dataclass(frozen=True)
class Prepared:
    """Standardized pointwise distances for each scored training event."""

    events: tuple[tuple[np.ndarray, np.ndarray], ...]

    def bound(self, *, sd: float | None = None, length: float | None = None) -> float:
        """Return equal-event NMSE or a lower bound on whitened SSE."""
        if (sd is None) != (length is None) or (
            sd is not None
            and (not np.isfinite([sd, length]).all() or sd <= 0 or length < 0)
        ):
            raise ValueError("Invalid observation law")
        with np.errstate(all="ignore"):
            if sd is None:
                value = np.mean([np.mean(d**2) for _, d in self.events])
            else:
                value = sum(_correlated(t, d / sd, length) for t, d in self.events)
        return float(value * (1 - 1e-9)) if np.isfinite(value) else 0.0


def prepare(spec: dict, rows: list[dict], scales: dict[str, float]) -> Prepared:
    """Compute coefficient-independent flux limits on training data only."""
    train = solver._rows(rows, "train")
    graph = spec["graph"]
    f = solver.validate_formula(graph, spec["formula"])
    rules, kinds = graph["initializers"], graph["variable_types"]
    first = train[0]
    known = first.inputs.keys() | first.auxiliaries.keys() | first.covariates.keys()
    readings = known | first.targets.keys() | {"t"}
    if any(
        r["mode"] == "observed_initial"
        and r.get("channel") not in readings - {f"state0_{k}" for k in rules}
        for r in rules.values()
    ):
        raise ValueError("Missing or shadowed initial reading")
    if (
        not scales
        or set(scales) - (first.targets.keys() & kinds.keys())
        or not all(np.isfinite(v) and v > 0 for v in scales.values())
        or set(kinds) & (known | {"t"})
        or "t" in known
        or set(kinds.values()) - {"differential", "algebraic"}
        or set(f["parameters"]) & known
        or set(graph["sources"]) != set(kinds)
        or any(set(s) - kinds.keys() - known - {"t"} for s in graph["sources"].values())
    ):
        raise ValueError("Invalid loss, graph or forcing channels")
    algebra = set(kinds) - rules.keys()
    order = tuple(
        TopologicalSorter(
            {k: set(graph["sources"][k]) & algebra for k in algebra}
        ).static_order()
    )
    trees = {
        k: RestrictedParser().parse(v, location=k).tree.body
        for k, v in f["equations"].items()
    }
    with np.errstate(all="ignore"):
        return Prepared(tuple(_event(r, trees, rules, order, scales) for r in train))
