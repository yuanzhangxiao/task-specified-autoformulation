"""Select an event to distinguish a graph statement before its outcome is known.

This is an optional, design-only research calculation under the fitted Gaussian
point mixture. It never replaces the confirmatory split or the graph closure.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import softmax

from . import projection, risk


@dataclass(frozen=True)
class Budget:
    delta: float = 0.01
    epsilon: float = 0.01
    bins: int = 256
    steps: tuple[int, ...] = (128, 512, 2048, 8192, 16384)

    def __post_init__(self):
        if (
            not 0 < self.delta < 1
            or not 0 < self.epsilon < 1
            or self.steps != tuple(sorted(set(self.steps)))
            or any(type(n) is not int or n <= 0 for n in self.steps)
        ):
            raise ValueError("Invalid Monte Carlo allocation")
        risk.Grid.make(self.bins)


def probabilities(
    law: projection.Mixture, labels: np.ndarray, observations: np.ndarray
) -> np.ndarray:
    """Gaussian point-mixture posterior, centered to avoid large common offsets."""
    if labels.dtype != bool or labels.shape != law.sd.shape or not np.all(law.sd == 1):
        raise ValueError("Require binary labels and white point components")
    x = law.means - law.means[0]
    obs = np.atleast_2d(observations)
    if obs.ndim != 2 or obs.shape[1] != x.shape[1] or not np.isfinite(obs).all():
        raise ValueError("Invalid observation shape")
    scores = (obs - law.means[0]) @ x.T - 0.5 * np.sum(x * x, axis=1) + law.log_weights
    if not np.isfinite(scores).all():
        raise ArithmeticError("Unresolved likelihood")
    return np.clip(softmax(scores, axis=1) @ labels, 0, 1)


def draw(
    law: projection.Mixture, rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a fresh draw from a conditional predictive law."""
    if not np.all(law.sd == 1) or n < 1:
        raise ValueError("Need a positive batch of white Gaussian predictions")
    ind = rng.choice(len(law.means), size=n, p=np.exp(law.log_weights))
    return law.means[ind] + rng.normal(size=(n, law.means.shape[1])), ind


def select(
    laws: list[projection.Mixture],
    labels: np.ndarray,
    *,
    seed: int,
    budget: Budget | None = None,
) -> dict:
    """Stop when the chosen design is epsilon-optimal for the specified roster."""
    if budget is None:
        budget = Budget()
    if not laws or any(
        not np.array_equal(m.log_weights, laws[0].log_weights)
        or m.means.shape != laws[0].means.shape
        for m in laws
    ):
        raise ValueError("Require equal observation budgets and the same prior")
    stats = [risk.bounds(m, labels, bins=budget.bins) for m in laws]
    if any(r["status"] != "conditional_on_named_models" for r in stats):
        return {"status": stats[0]["status"], "choice": None}
    k = len(laws)
    lo = np.array([r["lower_brier"] for r in stats])
    hi = np.array([r["upper_brier"] for r in stats])
    simulation = np.zeros(k, dtype=int)
    total = np.zeros(k, float)
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(k)]

    # Only rival plans count against regret, even when a single plan remains.
    def gap():
        if k == 1:
            return 0.0
        best = int(np.argmin(hi))
        return float(max(0.0, hi[best] - np.min(np.delete(lo, best))))

    analytic_gap = gap()
    for n in budget.steps:
        if gap() <= budget.epsilon:
            break
        rad = 0.25 * math.sqrt(
            math.log(2 * k * len(budget.steps) / budget.delta) / (2 * n)
        )
        for i in np.flatnonzero((lo <= hi.min()) & (lo < hi)):
            y, _ = draw(laws[i], rng[i], int(n - simulation[i]))
            p = probabilities(laws[i], labels, y)
            total[i] += float(np.sum(p * (1 - p)))
            simulation[i] = n
            lo[i] = max(lo[i], total[i] / n - rad)
            hi[i] = min(hi[i], total[i] / n + rad)
        if np.any(lo > hi):
            return {"status": "incompatible_bounds", "choice": None}
    return {
        "status": "within_tolerance" if gap() <= budget.epsilon else "budget",
        "choice": int(np.argmin(hi)),
        "prior_brier": stats[0]["prior_brier"],
        "analytic_gap": analytic_gap,
        "regret_bound": gap(),
        "analytic": [[r["lower_brier"], r["upper_brier"]] for r in stats],
        "lower": lo.tolist(),
        "upper": hi.tolist(),
        "work": simulation.tolist(),
        "budget": asdict(budget),
    }
