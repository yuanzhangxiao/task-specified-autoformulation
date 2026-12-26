"""Can a change of hidden coordinates erase a shared process from hidden rates?

Keep measured outputs fixed. For w = A z + B y + c with A invertible, equal
hidden starts force B to annihilate every measured start difference. An effect
(p,q) on (y,z) becomes (p,A q + B p). With q nonzero, its hidden component can
be removed iff p lies outside the span of those differences. This statement is
about a single process column in a specified decomposition. It says nothing
about nonlinear changes, splitting a process or the identity of a latent stock.
"""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

from scripts.feedback_paths import graph

Vector = tuple[Fraction, ...]


def dot(x: Vector, y: Vector) -> Fraction:
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def subtract(x: Vector, k: Fraction, y: Vector) -> Vector:
    return tuple(a - k * b for a, b in zip(x, y, strict=True))


def witness(starts: list[Vector], effect: Vector) -> dict:
    """Give an exact combination of starts or a linear functional separating p."""
    d = len(effect)
    if not starts or not d or not any(effect) or any(len(r) != d for r in starts):
        raise ValueError("Need a nonzero process and aligned measured starts")
    if any(type(v) is not Fraction for r in [*starts, effect] for v in r):
        raise ValueError("The audit requires exact coordinates")
    basis = []
    indices = []
    unit = Fraction(1)
    zero = Fraction()
    diffs = [subtract(row, unit, starts[0]) for row in starts]

    def reduce_row(row):
        weights = (zero,) * d
        for pivot, vector, coeffs in basis:
            weights = subtract(weights, -row[pivot], coeffs)
            row = subtract(row, row[pivot], vector)
        return row, weights

    for i, delta in enumerate(diffs):
        row, weights = reduce_row(delta)
        if not any(row):
            continue
        pivot = next(j for j, v in enumerate(row) if v)
        coeffs = tuple(
            (int(j == len(basis)) - v) / row[pivot] for j, v in enumerate(weights)
        )
        indices.append(i)
        basis.append((pivot, tuple(v / row[pivot] for v in row), coeffs))
        if len(basis) == d:
            break
    row, weights = reduce_row(effect)
    info = {
        "rank": len(basis),
        "different_starts": len(set(starts)),
        "dimension": d,
        "effect": list(map(str, effect)),
    }
    if not any(row):
        # p is a linear combination of the independent differences.
        pairs = [(i, weights[j]) for j, i in enumerate(indices) if weights[j]]
        check = effect
        for i, k in pairs:
            check = subtract(check, k, diffs[i])
        if any(check):
            raise ArithmeticError("Failed span certificate")
        return info | {
            "removable": False,
            "differences": [[i, str(k)] for i, k in pairs],
        }
    # Solve for an annihilator by choosing one free coordinate of the residual.
    a = next(j for j, v in enumerate(row) if v)
    ell = tuple(unit if j == a else zero for j in range(d))
    for pivot, vector, _ in reversed(basis):
        value = -dot(vector, ell)
        ell = (*ell[:pivot], value, *ell[pivot + 1 :])
    scale = dot(ell, effect)
    ell = tuple(v / scale for v in ell)
    if dot(ell, effect) != unit or any(dot(ell, r) for r in diffs):
        raise ArithmeticError("Failed separation certificate")
    return info | {"removable": True, "functional": list(map(str, ell))}


def inspect(b, record, settings, events, *, clean: bool) -> list[dict]:
    """Use only the normalized observed starts and the fitted graph on clean events."""
    if clean is not True or b.task.initialization != "common_hidden_preparation":
        return []
    if "model" not in record["option"]:
        return []
    model = graph.restore(b, record["option"]["model"])
    theta = record["result"]["theta"]
    scales = [settings["scale"][b.keys[y]] for y in b.y]
    if not events or any(not isfinite(v) or v <= 0 for v in scales):
        raise ValueError("Missing training events or invalid measurement scales")
    starts = [
        tuple(
            Fraction(float(r["targets"][b.keys[y]][0])) / Fraction(float(a))
            for y, a in zip(b.y, scales, strict=True)
        )
        for r in events
    ]
    result = []
    for index, flow in enumerate(model.flows):
        if not isfinite(theta[index]):
            raise ValueError("Invalid process gain")
        signs = {e[1:]: Fraction(1 if e.startswith("+") else -1) for e in flow.effects}
        p = tuple(signs.get(k, Fraction()) for k in b.y)
        q = tuple(signs.get(k, Fraction()) for k in model.z)
        if not theta[index] or not any(p) or not any(q):
            continue
        result.append(
            witness(starts, p)
            | {
                "process": index + 1,
                "effects": list(flow.effects),
                "hidden": list(map(str, q)),
            }
        )
    return result
