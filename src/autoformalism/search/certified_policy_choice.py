"""Return an ODE construction policy only when it improves on a fixed reference.

The caller freezes policies, pairing, caps, compute prices and sample size
before calibration. One row is a whole independently sampled task from the
deployment population. Related trajectories, folds and repeated seeds belong
in a single task outcome. Paired losses include failures and abstentions.

The confidence claim compares expected capped loss plus priced compute.
For each frozen policy, its task-level loss and compute usage must be bounded
under deployment by the caller's caps. Prices revalue identical policy runs;
if changing a price changes the decisions, register distinct frozen policies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, log, sqrt
from statistics import mean, stdev


@dataclass(frozen=True)
class PolicyOutcome:
    """Terminal task loss (including failure penalties) and computation consumed."""

    loss: float
    cost: float


@dataclass(frozen=True)
class TaskOutcomes:
    """Paired outcomes for every registered policy on a single calibration task."""

    task_id: str
    outcomes: Mapping[str, PolicyOutcome]


def _endpoint(
    tasks: Sequence[TaskOutcomes],
    name: str,
    reference: str,
    price: float,
    limit: float,
    log_inv_alpha: float | None,
) -> dict:
    """Bound paired loss difference using its range and observed variance."""
    differences = [
        (row.outcomes[name].loss - row.outcomes[reference].loss)
        + price * (row.outcomes[name].cost - row.outcomes[reference].cost)
        for row in tasks
    ]
    n = len(differences)
    observed = mean(differences) if n else None
    hoeffding = bernstein = radius = upper = None
    if log_inv_alpha is not None:
        hoeffding = limit * sqrt(2 * log_inv_alpha / n)
        radius = hoeffding
        if n >= 2:
            # Maurer & Pontil (2009), Theorem 4, rescaled to [-limit,limit].
            # stdev uses the unbiased n-1 sample variance.
            log_term = log(2) + log_inv_alpha
            bernstein = stdev(differences) * sqrt(2 * log_term / n) + limit * (
                14 * log_term / (3 * (n - 1))
            )
            radius = min(hoeffding, bernstein)
        upper = min(limit, observed + radius)
    return {
        "price": price,
        "mean_difference": observed,
        "hoeffding_radius": hoeffding,
        "empirical_bernstein_radius": bernstein,
        "radius": radius,
        "upper_bound": upper,
    }


def certify_policy(
    tasks: Sequence[TaskOutcomes],
    *,
    reference: str,
    challengers: Sequence[str],
    loss_cap: float,
    cost_cap: float,
    price_interval: tuple[float, float],
    delta: float = 0.05,
    independent_calibration: bool = False,
) -> dict:
    """Bound each challenger's excess risk simultaneously over all compute prices.

    At each endpoint p, the task-level paired difference lies in [-M, M],
    M = loss_cap + p * cost_cap. One-sided Hoeffding and empirical Bernstein
    each receive a share of delta over challengers and distinct endpoints.
    For a single task, only Hoeffding is available. Reference for the variance
    bound: https://arxiv.org/abs/0907.3740 (Theorem 4). The
    true expected difference is affine in price, so negative upper bounds at
    both endpoints suffice throughout the interval. Ties retain the reference.

    Independent calibration is a caller assertion about fixed, out-of-sample calibration
    tasks and representative joint policy outcomes; unique task IDs alone
    cannot establish it. Without calibration satisfying those assumptions,
    return descriptive differences and the reference, with no confidence bound.
    """
    if (
        not reference
        or not challengers
        or any(not name for name in challengers)
        or reference in challengers
        or len(set(challengers)) != len(challengers)
    ):
        raise ValueError("Register one reference and distinct named challengers")
    if len(price_interval) != 2:
        raise ValueError("Register a lower and upper computation price")
    low, high = price_interval
    if (
        not all(isfinite(v) and v >= 0 for v in (low, high, loss_cap, cost_cap))
        or low > high
        or not isfinite(loss_cap + high * cost_cap)
        or not 0 < delta < 1
        or type(independent_calibration) is not bool
    ):
        raise ValueError("Invalid bounds, confidence level or calibration declaration")
    policies = {reference, *challengers}
    ids = {task.task_id for task in tasks}
    if len(ids) != len(tasks) or any(not name for name in ids):
        raise ValueError("Each independent unit needs one unique task ID")
    for task in tasks:
        if set(task.outcomes) != policies:
            raise ValueError(
                f"Incomplete or unregistered policy pairing: {task.task_id}"
            )
        for outcome in task.outcomes.values():
            if not (0 <= outcome.loss <= loss_cap and 0 <= outcome.cost <= cost_cap):
                raise ValueError(f"Outcome exceeds registered bounds: {task.task_id}")

    prices = sorted(set(price_interval))
    comparisons = len(challengers) * len(prices)
    has_bound = independent_calibration and bool(tasks)
    methods = 2 if len(tasks) >= 2 else 1
    log_inv_alpha = log(comparisons * methods) - log(delta) if has_bound else None
    results = {}
    for name in challengers:
        endpoints = [
            _endpoint(tasks, name, reference, p, loss_cap + p * cost_cap, log_inv_alpha)
            for p in prices
        ]
        worst = max(row["upper_bound"] for row in endpoints) if has_bound else None
        results[name] = {"endpoints": endpoints, "worst_upper_bound": worst}

    improvements = [
        (result["worst_upper_bound"], name)
        for name, result in results.items()
        if has_bound and result["worst_upper_bound"] < 0
    ]
    selected = min(improvements)[1] if improvements else reference
    if improvements:
        status = "certified_improvement"
    elif not tasks:
        status = "no_calibration_tasks"
    elif not independent_calibration:
        status = "descriptive_only"
    else:
        status = "insufficient_evidence"
    return {
        "selected": selected,
        "reference": reference,
        "status": status,
        "n_tasks": len(tasks),
        "independent_calibration": independent_calibration,
        "delta": delta,
        "comparisons": comparisons,
        "simultaneous_intervals": comparisons * methods if has_bound else 0,
        "challengers": results,
    }
