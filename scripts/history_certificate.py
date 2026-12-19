"""Bound joint refits across events for any fixed shared coefficients.

Conditional on identical grids, causal piecewise-linear forcing and deterministic
rollouts. The proofs concern exact arithmetic. Exact integer span construction
avoids a tolerance-based rank decision. Final weighting and whitening use floats
with padding, not a verified enclosure for a floating-point ODE solver.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from graphlib import TopologicalSorter
from itertools import groupby
from math import fsum, gcd

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.public_freeze_policy import _ancestors


def affine(expression: str, parameters: set[str]) -> bool:
    """Sufficient test for joint affinity in every non-parameter symbol.

    A parameter-only expression is constant across events wherever defined.
    Never substitute a particular parameter vector, even if an edge is zero.
    """

    def degree(node: ast.expr) -> int:
        if isinstance(node, ast.Constant):
            return 0
        if isinstance(node, ast.Name):
            return int(node.id not in parameters)
        if isinstance(node, ast.UnaryOp):
            return degree(node.operand)
        if isinstance(node, ast.Call):
            return 2 if any(degree(a) for a in node.args) else 0
        if isinstance(node, ast.BinOp):
            a, b = degree(node.left), degree(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return max(a, b)
            if isinstance(node.op, ast.Mult):
                return min(2, a + b)
            if isinstance(node.op, ast.Div):
                return 2 if b else a
            if isinstance(node.op, ast.Pow):
                return 2 if a or b else 0
        return 2

    return (
        degree(RestrictedParser().parse(expression, location="affine").tree.body) <= 1
    )


def _integers(column) -> tuple[list[int], int]:
    """All finite binary float denominators divide the largest one."""
    pairs = [float(x).as_integer_ratio() for x in column]
    common = max(b for _, b in pairs)
    return [a * (common // b) for a, b in pairs], common


def _dot(a: list[int], b: list[int]) -> int:
    return sum(x * y for x, y in zip(a, b, strict=True))


class _Span:
    """Fraction-free Gram-Schmidt, including arbitrarily small directions."""

    def __init__(self, size: int):
        self.basis: list[tuple[list[int], int]] = []
        self.add([1] * size)

    def add(self, column) -> None:
        v, _ = _integers(column)
        for q, norm in self.basis:
            projection = _dot(v, q)
            if projection:
                v = [x * norm - y * projection for x, y in zip(v, q, strict=True)]
                divisor = gcd(*v)
                if not divisor:
                    return
                v = [x // divisor for x in v]
        if any(v):
            self.basis.append((v, _dot(v, v)))

    def residual(self, column) -> list[float]:
        v, d = _integers(column)
        projected = list(map(Fraction, v))
        for q, norm in self.basis:
            a = Fraction(_dot(v, q), norm)
            projected = [x - a * y for x, y in zip(projected, q, strict=True)]
        return [float(x / d) for x in projected]


def _within(column, groups) -> list[float]:
    """Project away one free prediction per identical-prefix group."""
    v, d = _integers(column)
    result = [0.0] * len(v)
    for ids in groups:
        total = sum(v[j] for j in ids)
        for j in ids:
            result[j] = (len(ids) * v[j] - total) / (d * len(ids))
    return result


@lru_cache(maxsize=64)
def _project(
    initials: tuple, forcing: tuple, target: tuple, linear: bool
) -> np.ndarray:
    """Return current and preceding readings projected at the current time.

    At sample i an affine rollout lies in the span of ones, initial columns
    and supplied observations through i. This follows by induction through
    every linear interpolation and RK stage. Independently, equal histories
    must share forecasts, even for nonlinear equations. Both spaces expand
    with i, so each also contains the preceding forecast. This is why we
    project the preceding reading again when computing whitened errors.
    """
    n = len(target)
    result = np.zeros((2, 2, len(target[0]) - 1, n))
    if n < 2:
        return result
    space = _Span(n)
    if linear:
        for col in zip(*initials, strict=True):
            space.add(col)
    labels = list(initials)
    for i, col in enumerate(zip(*target, strict=True)):
        groups = {}
        for j, (prefix, external) in enumerate(zip(labels, forcing, strict=True)):
            groups.setdefault((prefix, *(v[i] for v in external)), []).append(j)
        for index, ids in enumerate(groups.values()):
            for j in ids:
                labels[j] = index
        if linear:
            for rows in zip(*forcing, strict=True):
                space.add([r[i] for r in rows])
        if len(groups) == n and (not linear or len(space.basis) == n):
            break
        if not i:
            continue
        for offset in range(min(2, i)):
            values = col if not offset else [r[i - 1] for r in target]
            if len(groups) < n:
                result[0, offset, i - 1] = _within(values, groups.values())
            if linear:
                result[1, offset, i - 1] = space.residual(values)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Prepared:
    """Projected residuals reusable across observation error assumptions."""

    blocks: tuple[tuple[tuple[float, ...], float, np.ndarray], ...]
    pairs: int

    def bound(
        self, *, sd: float | None = None, length: float | None = None
    ) -> dict[str, float]:
        """Return post-initial NMSE, or whitened SSE using relative length."""
        if (sd is None and length is not None) or (
            sd is not None
            and (
                length is None
                or not np.isfinite([sd, length]).all()
                or sd <= 0
                or length < 0
            )
        ):
            raise ValueError("Supply positive sd and nonnegative length together")
        result = []
        for times, scale, block in self.blocks:
            a, b = block[:, 0], block[:, 1]
            if sd is None:
                loss = (
                    np.sum((a / scale) ** 2, axis=(1, 2))
                    / (len(times) - 1)
                    / self.pairs
                )
            else:
                diff = a.copy()
                if length:
                    dt = np.diff(times[1:])[:, None] / (length * (times[-1] - times[0]))
                    # Subtract a roundoff margin before dividing by small steps.
                    prev = np.exp(-dt) * b[:, 1:]
                    pad = 32 * np.finfo(float).eps * (abs(a[:, 1:]) + abs(prev))
                    diff[:, 1:] = np.maximum(abs(a[:, 1:] - prev) - pad, 0) / np.sqrt(
                        -np.expm1(-2 * dt)
                    )
                loss = np.sum(((diff / scale) / sd) ** 2, axis=(1, 2))
            if not np.isfinite(loss).all():
                raise ValueError("Ill-conditioned observation law")
            result.append((loss[0], loss[1], max(loss)))
        return {
            k: fsum(v) * (1 - 1e-12)
            for k, v in zip(
                ("identical", "span", "lower"), zip(*result, strict=True), strict=True
            )
        }


def _scope(spec: dict, train: list, scales: dict):
    """Verify the declared graph and all initial dependencies before pruning."""
    graph = spec["graph"]
    kinds, rules, sources = (
        graph[k] for k in ("variable_types", "initializers", "sources")
    )
    first = train[0]
    external = (
        set(first.inputs) | set(first.auxiliaries) | set(first.covariates) | {"t"}
    )
    readings = external | set(first.targets)
    if (
        set(kinds) != set(sources)
        or not scales
        or set(scales) - set(first.targets)
        or set(scales) - set(kinds)
        or set(kinds) & external
        or set(kinds.values()) - {"differential", "algebraic"}
        or any(set(v) - set(kinds) - external for v in sources.values())
        or not all(np.isfinite(s) and s > 0 for s in scales.values())
    ):
        raise ValueError("Invalid graph, targets, external sources or scales")
    formula = solver.validate_formula(graph, spec["formula"])
    params = set(formula["parameters"])
    algebra = set(kinds) - set(rules)
    TopologicalSorter({k: set(sources[k]) & algebra for k in algebra}).prepare()
    linear = {k: affine(v, params) for k, v in formula["equations"].items()}
    initial = {}
    for state, rule in rules.items():
        mode = rule["mode"]
        if (
            mode not in {"observed_initial", "value", "map"}
            or rule.get("scope", "shared_training") != "shared_training"
            or rule.get("state_initials")
        ):
            raise ValueError("Unsupported initializer or trajectory-specific scope")
        if mode == "observed_initial":
            initial[state] = {rule["channel"]}
        else:
            initial[state] = set(rule.get("public_initials", []))
            linear[state] &= affine(formula["initializers"][state], params)
        if not initial[state] <= readings:
            raise ValueError("Unknown initial source")
    for name in sorted(scales):
        states, drivers = _ancestors(name, sources)
        inputs = set().union(*(initial[s] for s in states if s in initial))
        yield name, sorted(inputs), sorted(drivers), all(linear[s] for s in states)


def prepare(spec: dict, rows: list[dict], scales: dict[str, float]) -> Prepared:
    """Prepare one graph using only complete public training events."""
    train = solver._rows(rows, "train")
    ordered = sorted(train, key=lambda r: r.time)
    blocks = []
    for name, inputs, drivers, linear in _scope(spec, train, scales):
        for times, group in groupby(ordered, key=lambda r: r.time):
            initials, forcing, target = [], [], []
            for row in group:
                public = (
                    {"t": times}
                    | row.inputs
                    | row.auxiliaries
                    | {k: (v,) * len(times) for k, v in row.covariates.items()}
                )
                observed = public | row.targets
                initials.append(tuple(observed[k][0] for k in inputs))
                forcing.append(tuple(public[k] for k in drivers))
                target.append(row.targets[name])
            projected = _project(tuple(initials), tuple(forcing), tuple(target), linear)
            blocks.append((times, scales[name], projected))
    return Prepared(tuple(blocks), len(train) * len(scales))


def bound(
    spec: dict,
    rows: list[dict],
    scales: dict[str, float],
    *,
    sd: float | None = None,
    length: float | None = None,
) -> dict[str, float]:
    """Lower bound valid for the full shared-coefficient family on these rows."""
    return prepare(spec, rows, scales).bound(sd=sd, length=length)
