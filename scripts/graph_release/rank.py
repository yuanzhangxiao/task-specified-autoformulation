"""Research-only rank calibration on graph-implied Gaussian contrasts.

All simulations for one intersection use a fixed, pre-issued likelihood ratio
and a fixed sample budget. Early stopping reveals the same binary decision as
the full rank. A stopped count is never reported as a p-value.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, fsum, lgamma, log

import numpy as np

from . import invariant, projection


@dataclass(frozen=True)
class Plan:
    total: int = 4000  # including one measured score
    reject_ranks: int = 100

    def __post_init__(self):
        if (
            type(self.total) is not int
            or type(self.reject_ranks) is not int
            or not 1 <= self.reject_ranks < self.total <= 1_000_000
        ):
            raise ValueError("Require 1 <= rejected ranks < total <= 1000000")

    def performance(self) -> dict[str, float]:
        """Local theorem for a continuous score and exchangeable null draws."""
        n, k = self.total, self.reject_ranks
        a = k / n
        miss = exp(
            lgamma(n)
            - lgamma(k + 1)
            - lgamma(n - k)
            + k * log(a)
            + (n - k) * log(1 - a)
        )
        work = fsum(h * fsum(1 / m for m in range(h + 1, n + 1)) for h in (k, n - k))
        return {
            "size": a,
            "oracle_power_fraction_lower": 1 - miss,
            "mean_simulations_null": work,
        }


def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("Require a finite score vector")
    return x


def _below(null, score):
    # Ties, including potential numerical ties, count against a rejection.
    return null + 1e-10 * (1.0 + abs(null) + abs(score)) < score


def stop(plan: Plan, score: float, reference: Iterable[float]) -> tuple[bool, int]:
    """Stop once every possible continuation has the same test decision."""
    if not np.isfinite(score):
        raise ValueError("Require finite score")
    high = 0
    for n, item in enumerate(reference, 1):
        if not np.isfinite(item):
            raise ValueError("Require finite simulation")
        high += int(not _below(item, score))
        if high >= plan.reject_ranks:
            return False, n
        if n - high >= plan.total - plan.reject_ranks:
            return True, n
    raise ValueError("Insufficient simulations for fixed decision")


def batch(
    plan: Plan, scores: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Report the fixed decision and exact first decisive draw for each trial."""
    y = _finite(scores)
    ref = _finite(reference)
    if len(ref) + 1 != plan.total:
        raise ValueError("Unexpected reference length")
    k, h = plan.reject_ranks, plan.total - plan.reject_ranks
    decision = np.zeros(len(y), dtype=bool)
    spent = np.zeros(len(y), dtype=int)
    # Limit temporary storage regardless of the number of repeated observations.
    width = min(128, max(1, 1_000_000 // plan.total))
    for lo in range(0, len(y), width):
        chunk = slice(lo, lo + width)
        smaller = _below(ref[None, :], y[chunk, None])
        issue = smaller.sum(axis=1) >= h
        decision[chunk] = issue
        # After fixing the decision only count toward its boundary.
        hits = np.cumsum(smaller == issue[:, None], dtype=np.int32, axis=1)
        spent[chunk] = 1 + np.argmax(hits >= np.where(issue, h, k)[:, None], axis=1)
    return decision, spent


def local(
    plan: Plan,
    law: projection.Mixture,
    labels: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare the same projected score to the universal and simulated thresholds.

    Under the null all group contrasts are centered. Independent unit Gaussians
    give the correct projected law without estimating any nuisance level.
    """
    score = invariant.marginal(law, labels, y)
    fixed = invariant.separated(score, plan.reject_ranks / plan.total)
    if projection.Projection.build(labels).dimensions == 0:
        return fixed, np.zeros_like(fixed), np.zeros(len(score), dtype=int)
    refs = rng.standard_normal((plan.total - 1, len(labels)))
    values = invariant.marginal(law, labels, refs)
    decision, spent = batch(plan, score, values)
    if (decision[0], spent[0]) != stop(plan, float(score[0]), values):
        raise ArithmeticError("Stopping changed the reference decision")
    return fixed, decision, spent
