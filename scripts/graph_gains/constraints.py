"""Fit an input's response subject to separate non-degradation constraints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

if TYPE_CHECKING:
    from .local import Difference


class Exhausted(Exception):
    """The evaluation budget counts new rollouts rather than iterations."""


def squared(part: np.ndarray) -> np.ndarray:
    """Sum residual squares and their derivatives along sampled times."""
    residual = part[..., :1]
    weights = np.concatenate((residual, 2.0 * part[..., 1:]), axis=-1)
    return (residual * weights).sum(axis=0)


def losses(task: Difference, point: np.ndarray) -> np.ndarray:
    """One row per waveform, extremum and output with exact sensitivities."""
    curves = task.step(point)
    costs = [squared(v) for v in task.residuals(curves)]
    levels = []
    for idx, truth in task.levels:
        delta = curves[idx].copy()
        delta[..., 0] -= truth
        levels.append(squared(delta) / len(delta))
    return np.vstack([*costs, np.mean(levels, axis=0)])


class Constrained:
    """Cache the shared integration and track feasible points of the line search."""

    def __init__(self, task: Difference, budget: int):
        if budget < 1 or not task.levels:
            raise ValueError(
                "Need active trajectories and a positive evaluation budget"
            )
        self.task = task
        self.budget = budget
        self.observations = {}
        self.initial = losses(task, task.initial)
        self.observations[tuple(task.initial)] = self.initial
        self.target = self.initial[:, 0] * (1 - 1e-7)
        self.scale = np.maximum(self.initial[:, 0], 1e-12)
        self.count = len(task.blocks)
        self.best = task.initial.copy()
        self.cost = self.objective(self.initial)[0]

    def objective(self, values):
        return values[: 2 * self.count].sum(axis=0) / self.count

    def at(self, x: np.ndarray) -> np.ndarray:
        key = tuple(x)
        if key not in self.observations:
            if len(self.observations) >= self.budget:
                raise Exhausted
            raw = losses(self.task, x)
            self.observations[key] = raw
            value = self.objective(raw)[0]
            if value < self.cost and np.all(raw[:, 0] <= self.target):
                self.cost = value
                self.best = x.copy()
        return self.observations[key]

    def margin(self, x: np.ndarray) -> np.ndarray:
        return (self.target - self.at(x)[:, 0]) / self.scale

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        return -self.at(x)[:, 1:] / self.scale[:, None]


def solve(task: Difference, budget: int) -> tuple[np.ndarray, dict]:
    """Return only a feasible incumbent. The final independent gate still applies."""
    state = Constrained(task, budget)
    lower, upper = task.step.g.bounds

    def value(x):
        pair = state.objective(state.at(x))
        return pair[0], pair[1:]

    try:
        result = minimize(
            value,
            task.initial,
            method="SLSQP",
            jac=True,
            bounds=list(zip(lower, upper, strict=True)),
            constraints=[{"type": "ineq", "fun": state.margin, "jac": state.jacobian}],
            options={"ftol": 1e-11, "maxiter": budget},
        )
        status = str(result.message)
    except Exhausted:
        status = "evaluation_budget"
    return state.best, {
        "evaluations": len(state.observations),
        "objective": float(state.cost),
        "status": status,
        "initial": task.initial.tolist(),
        "changed": bool(not np.array_equal(state.best, task.initial)),
        "initial_losses": state.initial[:, 0].tolist(),
        "retained_losses": state.at(state.best)[:, 0].tolist(),
    }
