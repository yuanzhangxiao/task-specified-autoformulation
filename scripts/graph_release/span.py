"""Derive graph necessities from a single exact projection of a fixed dictionary.

Independent research module. Nothing in the frozen procedure imports this code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import chain

from . import minimax, precision, search
from .topology import Fact, Graph


@dataclass(frozen=True)
class Projection:
    """Each deletion removes all columns that can carry one basis coordinate."""

    columns: int
    squared_error: Fraction
    deletions: tuple[tuple[tuple[int, ...], Fraction], ...]
    threshold: Fraction

    @property
    def required(self) -> tuple[tuple[int, ...], ...]:
        """An empty clause proves the bound impossible for the entire dictionary."""
        if self.squared_error > self.threshold:
            return ((),)
        return tuple(ids for ids, err in self.deletions if err > self.threshold)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _reduce(cols: list[list[int]], response: list[int]):
    """Row-reduce [G | X'r | I] with G = X'X after exact column rescaling."""
    m = len(cols)
    right = [_dot(a, response) for a in cols]
    rows = [
        [Fraction(_dot(a, b)) for b in cols]
        + [Fraction(right[i])]
        + [Fraction(i == j) for j in range(m)]
        for i, a in enumerate(cols)
    ]
    pivots = {}
    for j in range(m):
        i = len(pivots)
        k = next((k for k in range(i, m) if rows[k][j]), None)
        if k is None:
            continue
        rows[i], rows[k] = rows[k], rows[i]
        rows[i] = [x / rows[i][j] for x in rows[i]]
        for k in range(m):
            if k != i and rows[k][j]:
                rows[k] = [
                    a - rows[k][j] * b for a, b in zip(rows[k], rows[i], strict=True)
                ]
        pivots[j] = i
    # The RHS I of a singular G is inconsistent. The pivot rows from an
    # arbitrary reduction need not contain the inverse of G[B,B]. Instead
    # invert that positive-definite block when non-pivot columns are present.
    if len(pivots) < m:
        basis = [cols[j] for j in pivots]
        _, _, restricted = _reduce(basis, response)
        diag = {j: restricted[i] for j, i in pivots.items()}
    else:
        diag = {j: rows[i][m + 1 + j] for j, i in pivots.items()}
    residual = Fraction(_dot(response, response)) - sum(
        right[j] * rows[i][m] for j, i in pivots.items()
    )
    directions = []
    for j, i in pivots.items():
        indices = tuple(a for a in range(m) if rows[i][a])
        if diag[j] <= 0 or j not in indices:
            raise ArithmeticError("Invalid projection basis")
        directions.append((indices, residual + rows[i][m] ** 2 / diag[j]))
    return residual, tuple(directions), diag


def project(data: minimax.Matrix) -> Projection:
    """All squared loss bounds in O(n m^2 + m^3) rational operations."""
    n, m = data.columns.shape
    diffs = [data.delta(i) for i in range(n)]
    scale = max(q.denominator for q in diffs)
    response = [q.numerator * (scale // q.denominator) for q in diffs]
    cols = [precision._integers(col) for col in data.columns.T]
    residual, directions, _ = _reduce(cols, response)
    if residual < 0:
        raise ArithmeticError("Negative squared loss")
    return Projection(
        m,
        residual / scale**2,
        tuple((ids, val / scale**2) for ids, val in directions),
        n * minimax.number(data.limit) ** 2,
    )


def _attach(problem: search.Problem, bounds: Projection) -> search.Problem:
    """Encode predicates on edit indices with private, disjoint marker edges."""
    if len(problem.edits) != bounds.columns or problem.evidence is not None:
        raise ValueError("Expected one edit per column and a bounded design")
    if not bounds.required:
        return problem
    prefix = "af_span_"
    names = {k for f in problem.requests for k in f[:2]}
    for g in [problem.base, *(e.graph for e in problem.edits)]:
        names.update(g.states)
        names.update(chain.from_iterable(g.edges | g.initial))
    if any(k.startswith(prefix) for k in names):
        raise ValueError("Reserved span marker name")
    facts = {
        i: Fact(prefix + str(i), prefix + "present")
        for i in chain.from_iterable(bounds.required)
    }
    edits = []
    for i, e in enumerate(problem.edits):
        if i in facts:
            edge = Graph(edges=frozenset({facts[i][:2]}))
            e = replace(e, graph=e.graph | edge)
        edits.append(e)
    clauses = tuple(frozenset(facts[i] for i in ids) for ids in bounds.required)
    return replace(problem, edits=tuple(edits), required=problem.required + clauses)


def solve(
    problem: search.Problem,
    data: minimax.Matrix,
    *,
    max_terms: int,
    limit: int,
    nodes: int,
    attempts: int,
    approve=None,
):
    """Precede the unchanged bounded solver by verified span restrictions."""
    q = project(data)
    found, report = minimax.solve(
        _attach(problem, q),
        data,
        max_terms=max_terms,
        limit=limit,
        nodes=nodes,
        attempts=attempts,
        approve=approve,
    )
    return found, report | {
        "projection": {
            "necessary": q.required,
            "rank": len(q.deletions),
            "threshold": str(q.threshold),
            "full_error": str(q.squared_error),
            "deletions": [(ids, str(v)) for ids, v in q.deletions],
        }
    }
