"""Independent experiments with fixed predictions from competing physical models.

Index zero is the specific hypothesis of interest. These relative posterior
calculations are not the subspace test and must not be combined as extra data.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, logit, logsumexp, ndtr, ndtri
from scipy.stats import chi2


@dataclass(frozen=True)
class Action:
    """World predictions and a common observation covariance per measurement block."""

    cost: int
    predictions: np.ndarray
    covariance: np.ndarray

    def __post_init__(self):
        x, v = self.predictions, self.covariance
        if (
            type(self.cost) is not int
            or self.cost < 1
            or x.ndim != 2
            or len(x) < 2
            or not x.shape[1]
            or v.shape != (x.shape[1], x.shape[1])
            or not np.isfinite(x).all()
            or not np.isfinite(v).all()
            or not np.allclose(v, v.T, rtol=1e-12, atol=0)
        ):
            raise ValueError("Invalid cost, model list or covariance")
        np.linalg.cholesky(v)
        x.setflags(write=False)
        v.setflags(write=False)

    def whiten(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.solve(np.linalg.cholesky(self.covariance), x.T).T

    def gram(self) -> np.ndarray:
        """Covariance of target versus rival log likelihood ratios."""
        d = self.whiten(self.predictions[0] - self.predictions[1:])
        return d @ d.T


def _validate(weights: np.ndarray, q: float) -> None:
    if (
        not 0 < q < 1
        or weights.ndim != 1
        or len(weights) < 2
        or not (weights > 0).all()
        or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Need positive prior masses summing to one and a threshold")


def log_critical(q: float, prior: float, power: float) -> float:
    """Minimum squared signal distance for two worlds and a skeptical prior."""
    if not (0.5 < power < 1 and 0 < prior < q < 1):
        raise ValueError("Require a threshold above the prior and power above one half")
    z = float(ndtri(power))
    return (z + math.sqrt(z * z + 2 * (logit(q) - logit(prior)))) ** 2


def measurement_count(
    distance2: float, required: float, rho: float = 0.0
) -> int | None:
    """Binary equal-cost blocks, each sharing fraction rho of its noise variance."""
    if (
        not 0 <= distance2 < math.inf
        or not 0 < required < math.inf
        or not 0 <= rho <= 1
    ):
        raise ValueError("Invalid squared separation or correlation")
    if distance2 >= required:
        return 1
    if distance2 <= required * rho:
        return None
    return math.ceil(required * (1 - rho) / (distance2 - required * rho))


def ceiling(gram: np.ndarray, weights: np.ndarray) -> float:
    """Models giving exactly identical predictions preserve their prior odds."""
    _validate(weights, 0.5)
    if gram.shape != (len(weights) - 1,) * 2 or np.any(np.diag(gram) < 0):
        raise ValueError("Incompatible information matrix")
    return float(weights[0] / (weights[0] + weights[1:][np.diag(gram) == 0].sum()))


def joint_power(
    gram: np.ndarray, weights: np.ndarray, q: float, *, truth: int = 0
) -> tuple[float, float]:
    """Bounds for any number of worlds via the individual posterior odds.

    Equal shares of the total allowed competing odds give a sufficient
    condition. Every single ratio must also pass when given the full budget.
    """
    top = ceiling(gram, weights)
    _validate(weights, q)
    if not 0 <= truth < len(weights):
        raise ValueError("Unknown world")
    if top < q:
        return 0.0, 0.0
    var = np.diag(gram)
    active = var > 0
    if not active.any():
        return 1.0, 1.0
    if top == q:
        return 0.0, 0.0
    allowed = 1 / q - 1 / top
    cut = np.log(weights[1:][active] / weights[0]) - math.log(allowed)
    mean = var / 2 - (gram[:, truth - 1] if truth else 0)
    scale = np.sqrt(var[active])
    p = ndtr((mean[active] - cut) / scale)
    miss = ndtr((cut + math.log(len(p)) - mean[active]) / scale)
    return max(0.0, 1 - float(miss.sum())), float(p.min())


def three_power(
    gram: np.ndarray, weights: np.ndarray, q: float, *, truth: int = 0
) -> float:
    """Three-world posterior threshold by a conditional Gaussian integral.

    Positive definite covariance or an exact alias. Refuse numerically
    singular non-aliased contrasts instead of silently assuming independence.
    """
    if len(weights) != 3:
        raise ValueError("Expected two competing likelihood ratios")
    lower, upper = joint_power(gram, weights, q, truth=truth)
    v = np.diag(gram)
    if (v == 0).any():
        return upper
    if not np.allclose(gram, gram.T, rtol=1e-12, atol=0):
        raise ValueError("Non-symmetric information matrix")
    m = v / 2 - (gram[:, truth - 1] if truth else 0)
    b = logit(q) + np.log(weights[1:] / weights[0])
    sd = np.sqrt(v)
    rho = gram[0, 1] / (sd[0] * sd[1])
    if not abs(rho) < 1 - 1e-10:
        raise ValueError("Singular likelihood contrasts. Use the general bounds")
    t0 = (b[0] - m[0]) / sd[0]

    def integrand(z: float) -> float:
        x = sd[0] * (z - t0)
        if x <= 0:
            return 0.0
        cut = b[1] - math.log(-math.expm1(-x))
        standardized = ((m[1] - cut) / sd[1] + rho * z) / math.sqrt(1 - rho**2)
        return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) * ndtr(standardized)

    val, error = (
        (0.0, 0.0)
        if t0 >= 12
        else quad(
            integrand, max(t0, -12.0), 12.0, epsabs=2e-12, epsrel=2e-12, limit=200
        )
    )
    if (
        not math.isfinite(val)
        or error > 1e-8
        or val < lower - 1e-8
        or val > upper + 1e-8
    ):
        raise ArithmeticError("Unresolved Gaussian integral")
    return float(val)


def _allocations(costs: tuple[int, ...], total: int) -> Iterator[tuple[int, ...]]:
    if len(costs) == 1:
        if total % costs[0] == 0:
            yield (total // costs[0],)
        return
    for n in range(total // costs[0] + 1):
        for later in _allocations(costs[1:], total - n * costs[0]):
            yield (n, *later)


def allocate(
    actions: list[Action], weights: np.ndarray, q: float, power: float, cap: int
) -> dict:
    """Finite exact cost search. Bound larger menus without claiming optimality."""
    _validate(weights, q)
    if (
        not actions
        or type(cap) is not int
        or cap < 1
        or not 0 < power < 1
        or any(len(a.predictions) != len(weights) for a in actions)
    ):
        raise ValueError("Inconsistent experimental designs")
    grams = np.array([a.gram() for a in actions])
    costs = tuple(a.cost for a in actions)
    top = ceiling(grams.sum(axis=0), weights)
    result = {
        "ceiling": top,
        "necessary_cost": None,
        "sufficient_cost": None,
        "first_allocations": [],
        "evaluated": 0,
        "last_shortfall": None,
    }
    if top < q:
        return result
    best_failure = None
    for total in range(cap + 1):
        solutions = []
        best = None
        for allocation in _allocations(costs, total):
            result["evaluated"] += 1
            gram = np.einsum("i,ijk->jk", np.array(allocation), grams)
            lo, hi = joint_power(gram, weights, q)
            exact = False
            if len(weights) == 2:
                lo = hi
                exact = True
            if (
                len(weights) == 3
                and hi >= power - 1e-10
                and ((np.diag(gram) == 0).any() or np.linalg.cond(gram) < 1e9)
            ):
                lo = hi = three_power(gram, weights, q)
                exact = True
            if hi >= power - 1e-10 and result["necessary_cost"] is None:
                result["necessary_cost"] = total
            row = {
                "counts": allocation,
                "lower": lo,
                "upper": hi,
                "quadrature_or_exact": exact,
            }
            if not best or best["upper"] < hi:
                best = row
            if lo > power + 1e-10:
                solutions.append(row)
        if solutions:
            result.update(
                sufficient_cost=total,
                first_allocations=solutions,
                last_shortfall=best_failure,
            )
            return result
        if best is not None:
            best_failure = {"cost": total, **best}
    result["last_shortfall"] = best_failure
    return result


def relative_assessment(
    observed: list[tuple[Action, np.ndarray]],
    weights: np.ndarray,
    q: float,
    alpha: float,
    outside_mass: float,
) -> dict:
    """Conditional posterior of world zero plus a separate absolute check.

    Each supplied block has its own known noise and independent observations.
    Unknown predictive means can obtain the saturated Gaussian likelihood.
    """
    _validate(weights, q)
    if not observed or not 0 < alpha < 1 or not 0 <= outside_mass < 1:
        raise ValueError("Invalid probability or no observations")
    values = []
    for action, v in observed:
        if (
            len(action.predictions) != len(weights)
            or v.shape != (action.predictions.shape[1],)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Incomplete evidence")
        values.append(action.whiten(action.predictions - v))
    errors = np.column_stack(values)
    log_rel = -0.5 * np.sum(errors**2, axis=1)
    if not np.isfinite(log_rel).all() or log_rel.max() < -1e8:
        raise ArithmeticError("Extreme observed residuals")
    log_joint = log_rel + np.log(weights)
    log_z = logsumexp(log_joint)
    prob = np.exp(log_joint - log_z)
    prob /= prob.sum()
    robust = float(
        prob[0] if outside_mass == 0 else prob[0] * expit(-logit(outside_mass) + log_z)
    )
    p = float(chi2.sf(-2 * log_rel[0], errors.shape[1]))
    return {
        "relative": prob.tolist(),
        "outside_lower": robust,
        "adequacy_p": p,
        "conditional_preference": bool(robust >= q and p > alpha),
    }
