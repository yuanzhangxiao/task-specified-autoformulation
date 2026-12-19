"""Fit bounded-error supports and learn graph clauses from sparse dual proofs.

For a fixed feature matrix X, vector r and bound b, a vector z with
|z'r| > b ||z||_1 forces a solution to include some column j with z'X_j != 0.
The proof is checked over exact values of the serialized design. HiGHS merely
proposes gains and witnesses. No solver status alone authorizes elimination.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import gcd, lcm

import numpy as np
from scipy.optimize import linprog

from . import search
from .topology import Fact, Graph


def number(x) -> Fraction:
    return Fraction(float(x))


@dataclass(frozen=True)
class Matrix:
    columns: np.ndarray
    measured: np.ndarray
    starts: np.ndarray
    limit: float

    def __post_init__(self):
        if (
            self.columns.ndim != 2
            or self.measured.shape != (self.columns.shape[0],)
            or self.starts.shape != self.measured.shape
            or len(self.measured) == 0
            or not np.isfinite(self.limit)
            or self.limit < 0
            or not all(
                np.isfinite(a).all() for a in (self.columns, self.measured, self.starts)
            )
        ):
            raise ValueError("Invalid frozen design or bound")

    def delta(self, i):
        return number(self.measured[i]) - number(self.starts[i])

    def valid(self, selected: tuple[int, ...], coefficients: tuple) -> bool:
        """A primal check for the finite matrix, independent of optimization."""
        b = number(self.limit)
        weights = [number(x) for x in coefficients]
        for i, x in enumerate(self.columns):
            fitted = sum(
                number(x[j]) * v for j, v in zip(selected, weights, strict=True)
            )
            if abs(self.delta(i) - fitted) > b:
                return False
        return True


@dataclass(frozen=True)
class Cut:
    rows: tuple[int, ...]
    coefficients: tuple[int, ...]
    any_of: tuple[int, ...]
    minimum_error: Fraction

    def record(self) -> dict:
        return {
            "rows": self.rows,
            "integer_weights": [str(v) for v in self.coefficients],
            "any_of": self.any_of,
            "minimum_error": str(self.minimum_error),
        }


def verify(
    data: Matrix, indices: tuple[int, ...], weights: tuple[int, ...]
) -> Cut | None:
    """Derive the complete set of columns able to defeat this lower bound."""
    if (
        not indices
        or len(indices) != len(weights)
        or len(indices) != len(set(indices))
        or any(not 0 <= i < len(data.measured) for i in indices)
        or any(type(v) is not int for v in weights)
        or not any(weights)
    ):
        raise ValueError("Invalid row combination")
    pairs = tuple(zip(indices, weights, strict=True))
    bound = abs(sum(data.delta(i) * w for i, w in pairs)) / sum(map(abs, weights))
    if bound <= number(data.limit):
        return None
    sensitive = tuple(
        j
        for j in range(data.columns.shape[1])
        if sum(w * number(data.columns[i, j]) for i, w in pairs)
    )
    return Cut(indices, weights, sensitive, bound)


def _kernel(x: np.ndarray):
    """A small exact integer basis of the left kernel via rational elimination."""
    n = x.shape[0]
    equations = [[number(v) for v in row] for row in x.T]
    pivots = []
    for i in range(n):
        k = len(pivots)
        chosen = next((j for j in range(k, len(equations)) if equations[j][i]), None)
        if chosen is None:
            continue
        equations[k], equations[chosen] = equations[chosen], equations[k]
        piv = equations[k][i]
        equations[k] = [v / piv for v in equations[k]]
        for j, row in enumerate(equations):
            if j != k and row[i]:
                equations[j] = [
                    v - row[i] * w for v, w in zip(row, equations[k], strict=True)
                ]
        pivots.append(i)
    for free in sorted(set(range(n)) - set(pivots)):
        z = [Fraction(int(i == free)) for i in range(n)]
        for k, i in enumerate(pivots):
            z[i] = -equations[k][free]
        scale = lcm(*(v.denominator for v in z))
        numer = [int(v * scale) for v in z]
        g = gcd(*numer)
        yield tuple(v // g for v in numer)


@dataclass(frozen=True)
class Attempt:
    gains: tuple[float, ...] | None
    proof: Cut | None


def fit(data: Matrix, selected: tuple[int, ...]) -> Attempt:
    """Seek a solution or a checkable obstruction. Failure leaves both open."""
    x = data.columns[:, selected]
    r = data.measured - data.starts
    size = len(selected)
    if not size:
        if data.valid((), ()):
            return Attempt((), None)
        row = int(np.argmax(abs(r)))
        return Attempt(None, verify(data, (row,), (1,)))
    scale = np.maximum(np.max(abs(x), axis=0), 1e-200)
    y_scale = max(float(np.max(abs(r))), data.limit, 1e-200)
    a = x / scale
    lp = linprog(
        np.r_[np.zeros(size), 1.0],
        A_ub=np.column_stack((np.vstack([a, -a]), -np.ones(2 * len(a)))),
        b_ub=np.r_[r, -r] / y_scale,
        bounds=[(None, None)] * size + [(0.0, None)],
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not lp.success or not np.isfinite(lp.x).all():
        return Attempt(None, None)
    v = tuple(float(z) for z in lp.x[:-1] * y_scale / scale)
    if np.isfinite(v).all() and data.valid(selected, v):
        return Attempt(v, None)
    dual = lp.ineqlin.marginals.reshape(2, -1)
    used = tuple(int(j) for j in np.flatnonzero(abs(dual[0] - dual[1]) > 1e-12))
    if not used or len(used) > size + 1:
        return Attempt(None, None)
    for vector in _kernel(x[list(used)]):
        witness = verify(data, used, vector)
        if witness is not None:
            if set(witness.any_of).intersection(selected):
                raise ArithmeticError("Invalid support exclusion")
            return Attempt(None, witness)
    return Attempt(None, None)


def marker(j: int) -> Fact:
    return Fact(f"af_selected_{j}", "af_support")


class Separation:
    """Auxiliary graph edges encode only the presence of selectable terms."""

    def __init__(self, n: int):
        self.markers = frozenset(marker(i) for i in range(n))
        self.cuts = {}

    @property
    def clauses(self):
        return (self.markers,)

    def individual(self):
        return ()

    def add(self, proof: Cut):
        f = frozenset(marker(i) for i in proof.any_of)
        if not f <= self.markers:
            raise ValueError("Column outside the library")
        if not any(c <= f for c in self.cuts):
            self.cuts = {c: v for c, v in self.cuts.items() if not f < c}
            self.cuts[f] = proof

    def obstruction(self, support):
        return next((c for c in self.cuts if not c & support), None)


def _attach(problem: search.Problem, cuts: Separation):
    if problem.evidence is not None or cuts.markers & problem.requests:
        raise ValueError("Require bounded observations and private column markers")
    edits = []
    for i, e in enumerate(problem.edits):
        f = marker(i)
        extra = Graph(edges=frozenset({(f.source, f.target)}))
        edits.append(search.Edit(e.name, e.graph | extra, e.cost, e.resources))
    endpoints = set(
        chain.from_iterable(
            pair
            for g in [problem.base, *(e.graph for e in problem.edits)]
            for pair in g.edges | g.initial
        )
    )
    if any(n == "af_support" or n.startswith("af_selected_") for n in endpoints):
        raise ValueError("Reserved marker name")
    return search.Problem(
        problem.base, tuple(edits), problem.required, problem.forbidden, cuts
    )


def solve(
    problem: search.Problem,
    data: Matrix,
    *,
    max_terms: int,
    limit: int,
    nodes: int,
    attempts: int,
    approve=None,
    learn: bool = True,
):
    """Cost-first separation with an explicit account of unresolved supports."""
    if (
        data.columns.shape[1] != len(problem.edits)
        or min(max_terms, limit, attempts) < 1
    ):
        raise ValueError("Incompatible dictionary or budget")
    cuts = Separation(len(problem.edits))
    answers = {}
    unknown = []
    work = {
        "fits": 0,
        "verified_exclusions": 0,
        "primal_verified": 0,
        "policy_refusals": 0,
        "out_of_attempts": 0,
    }
    if learn:
        # Every row whose change exceeds the allowed bound needs an active
        # column. Retain at most one witness per pattern of nonzero columns.
        seen = set()
        for i, row in enumerate(data.columns):
            key = np.packbits(row != 0).tobytes()
            if key not in seen and abs(data.delta(i)) > number(data.limit):
                proof = verify(data, (i,), (1,))
                if proof is not None:
                    cuts.add(proof)
                    seen.add(key)

    def accept(indices):
        if work["fits"] >= attempts:
            work["out_of_attempts"] += 1
            unknown.append(problem.cost(indices))
            return False
        work["fits"] += 1
        result = fit(data, indices)
        if result.proof is not None:
            work["verified_exclusions"] += 1
            if learn:
                cuts.add(result.proof)
        elif result.gains is not None:
            work["primal_verified"] += 1
            if approve is None or approve(indices, result.gains):
                answers[indices] = result.gains
                return True
            work["policy_refusals"] += 1
            unknown.append(problem.cost(indices))
        else:
            unknown.append(problem.cost(indices))
        return False

    result = search.search(
        _attach(problem, cuts),
        keep=1,
        nodes=nodes,
        budget=limit,
        can_complete=lambda p, _: len(p) <= max_terms,
        accept=accept,
    )
    unresolved = (
        [result.frontier]
        if result.status == "incomplete" and result.frontier is not None
        else []
    ) + unknown
    upper = result.solutions[0].cost if result.solutions else None
    lower = min([*unresolved, *([upper] if upper is not None else [])], default=None)
    status = (
        "minimum_cost"
        if upper is not None and lower == upper
        else "infeasible_in_dictionary"
        if upper is None and not unresolved
        else "incomplete"
    )
    return answers, {
        "status": status,
        "minimum_unresolved_cost": min(unresolved, default=None),
        "lower": lower,
        "upper": upper,
        "unknown_supports": len(unknown),
        "cuts": [v.record() for v in cuts.cuts.values()],
        "work": result.work | work,
        "frontier": result.frontier,
    }
