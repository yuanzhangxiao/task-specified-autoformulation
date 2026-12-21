"""Offer functional families a common continuous inner-parameter fitting budget."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from .design import Design
from .formula import DomainError, Unsupported, compile_form

BUDGET = 160
BOUND = 8.0


@dataclass(frozen=True)
class Problem:
    design: Design
    matrix: np.ndarray
    target: np.ndarray
    basis: np.ndarray
    residual: np.ndarray

    @classmethod
    def make(cls, design: Design, rows: list[dict], target: str) -> Problem:
        w = design.weights
        a = design.parent() * w[:, None]
        b = design.target(rows, target) * w
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        q = u[:, s > s[0] * 1e-12]
        return cls(design, a, b, q, b - q @ (q.T @ b))


@lru_cache(maxsize=4)
def _starts(size: int) -> np.ndarray:
    """Use the same low-discrepancy sequence at every invocation."""
    return BOUND * (2 * qmc.Halton(size, scramble=False).random(33)[1:] - 1)


def starts(size: int, axis: tuple[float, float]) -> np.ndarray:
    unit = np.array([*axis, 0.5][:size])
    levels = np.array([0.5, 1.0, 2.0, 4.0, 6.0])
    guided = levels[:, None] * unit
    if size == 3:
        guided[:, 2] = 0.5
    base = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [2.0, 2.0, 0.5], [2.0, -2.0, 0.5]]
    )[:, :size]
    return np.vstack((base, guided, _starts(size)))


class _BudgetReached(Exception):
    """The optimizer also spends calls when taking numerical differences."""


def optimize(
    p: Problem, text: str, pair: tuple[str, str], axis: tuple[float, float], source: str
) -> dict:
    """Profile a single term with a fresh linear refit at every trial point."""
    record = {
        "family": text,
        "source": source,
        "arguments": list(pair),
        "evaluations": 0,
    }
    try:
        form = compile_form(text)
    except Unsupported:
        return record | {"status": "unregistered_function"}
    except ValueError:
        return record | {"status": "invalid_expression"}
    record["old_operations"] = form.old_operations()
    x, y = (p.design.inputs[k] for k in pair)
    explicit = bool(form.parameters)
    dimension = len(form.parameters) if explicit else 2
    count = 0
    invalid = 0
    best = None
    best_loss = np.inf
    center = 0.0
    stop = BUDGET
    penalty = np.full_like(p.residual, 1 + np.linalg.norm(p.residual))

    def evaluate(theta):
        nonlocal count, invalid, best, best_loss, center
        if count >= stop:
            raise _BudgetReached
        count += 1
        try:
            z = (
                form.values(x, y, theta)
                if explicit
                else form.values(x * theta[0], y * theta[1])
            )
        except DomainError:
            invalid += 1
            return penalty
        # A free intercept absorbs this training-only change of coordinates.
        # Save the offset so that forecasts never use their own input mean.
        offset = float(np.mean(z))
        col = p.design.weights * p.design.response(z - offset)
        r = col - p.basis @ (p.basis.T @ col)
        norm = r @ r
        if norm <= 1e-24 * max(1.0, col @ col):
            invalid += 1
            return penalty
        err = p.residual - r * ((r @ p.residual) / norm)
        value = err @ err
        if value < best_loss:
            best_loss = float(value)
            best = theta.copy()
            center = offset
        return err

    trials = []
    for z in starts(dimension, axis):
        err = evaluate(z)
        if err is not penalty:
            trials.append((float(err @ err), z))
    # Retry other basins if a local optimum is found early. Every function
    # call, including invalid values and finite differences, is counted.
    for _, candidate in sorted(trials, key=lambda t: t[0]):
        if count >= BUDGET or best_loss < 1e-25:
            break
        try:
            least_squares(
                evaluate,
                candidate,
                bounds=(-BOUND, BOUND),
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
        except _BudgetReached:
            break
    record.update(evaluations=count, invalid_points=invalid)
    if best is None:
        return record | {"status": "no_valid_profile"}
    return record | {
        "status": "fitted",
        "center": center,
        "profile_loss": best_loss,
        "theta": best.tolist() if explicit else [],
        "scales": [1.0, 1.0] if explicit else best.tolist(),
    }
