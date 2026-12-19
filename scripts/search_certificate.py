"""Bayesian bounds for a fixed comparison, conditional on the fitting data."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import expit


def _logs(*values: np.ndarray) -> list[np.ndarray]:
    """Allow zero mass, represented by minus infinity, but no missing values."""
    xs = [np.asarray(x, float) for x in values]
    if any(
        x.ndim != 1
        or not x.size
        or x.shape != xs[0].shape
        or np.isnan(x).any()
        or np.isposinf(x).any()
        for x in xs
    ):
        raise ValueError("Expected aligned log masses")
    return xs


def bounded_scan(
    log_prior: np.ndarray,
    initial_upper: np.ndarray,
    exact: Callable[[int], float],
    tolerance: float,
) -> dict:
    """Stop once unvisited rows can change no posterior event by over tolerance.

    initial_upper bounds log likelihoods in the same units as exact. Only
    inspected bounds can be checked by the procedure itself. Evaluate rows
    with greatest remaining possible joint mass first, resolving ties by index.
    """
    prior, cap = _logs(log_prior, initial_upper)
    if not 0 <= tolerance < 1:
        raise ValueError("Invalid tolerance")
    upper = prior + cap
    order = np.argsort(-upper, kind="stable")
    remaining = np.logaddexp.accumulate(upper[order][::-1])[::-1]
    if not np.isfinite(remaining[0]):
        raise ValueError("No finite candidate mass")
    log_scores = np.full(prior.size, -np.inf)
    z = -np.inf
    for k, i in enumerate(order):
        ll = float(exact(int(i)))
        if np.isnan(ll) or ll > cap[i]:
            raise ValueError("Invalid likelihood or upper bound violated")
        log_scores[i] = prior[i] + ll
        z = np.logaddexp(z, log_scores[i])
        rem = remaining[k + 1] if k + 1 < len(order) else -np.inf
        if np.isfinite(z) and (
            rem == -np.inf
            or (tolerance > 0 and rem - z <= np.log(tolerance) - np.log1p(-tolerance))
        ):
            w = np.exp(log_scores - z)
            return {
                "indices": order[: k + 1].tolist(),
                "weights": (w / w.sum()).tolist(),
                "error_bound": float(expit(rem - z)),
            }
    raise ValueError("All likelihoods vanished")


def probability_bounds(
    labels: np.ndarray, log_prior: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[float, float]:
    """Sharp posterior bounds given rectangular intervals for log likelihoods."""
    mask = np.asarray(labels)
    p, lo, hi = _logs(log_prior, lower, upper)
    if mask.dtype != bool or mask.shape != p.shape or np.any(lo > hi):
        raise ValueError("Expected Boolean labels and valid intervals")

    def mass(x, group):
        return np.logaddexp.reduce((p + x)[group])

    u1, u0 = mass(hi, mask), mass(hi, ~mask)
    if u1 == -np.inf and u0 == -np.inf:
        raise ValueError("Impossible observation under all candidates")
    if u1 == -np.inf:
        return 0.0, 0.0
    if u0 == -np.inf:
        return 1.0, 1.0
    return float(expit(mass(lo, mask) - u0)), float(expit(u1 - mass(lo, ~mask)))


def omission_limit(upper: float, risk: float) -> float | None:
    """Largest unknown posterior mass tolerable when challenging a claim."""
    if not 0 <= upper <= 1 or not 0 < risk < 1:
        raise ValueError("Invalid probabilities")
    return (risk - upper) / (1 - upper) if upper <= risk else None


def decision_scan(
    labels: np.ndarray,
    log_prior: np.ndarray,
    initial_upper: np.ndarray,
    exact: Callable[[int], float],
    risk: float,
) -> dict:
    """Settle whether P(claim true) <= risk with no approximation tolerance.

    Rank by each unseen term's possible effect on the signed decision margin.
    This minimizes remaining margin interval width for each equal-cost prefix,
    without presuming it minimizes the realized stopping time.
    """
    prior, cap = _logs(log_prior, initial_upper)
    yes = np.asarray(labels)
    if yes.shape != prior.shape or yes.dtype != bool or not 0 < risk < 1:
        raise ValueError("Expected Boolean labels and interior risk")
    score = prior + cap + np.where(yes, np.log1p(-risk), np.log(risk))
    order = np.argsort(-score, kind="stable")

    def tails(mask):
        terms = np.where(mask, score, -np.inf)[order]
        return np.r_[np.logaddexp.accumulate(terms[::-1])[::-1], -np.inf]

    future_yes, future_no = tails(yes), tails(~yes)
    pos = neg = -np.inf
    for k, i in enumerate(order):
        ll = float(exact(int(i)))
        if np.isnan(ll) or ll > cap[i]:
            raise ValueError("Invalid likelihood or upper bound violated")
        if yes[i]:
            pos = np.logaddexp(pos, prior[i] + ll + np.log1p(-risk))
        else:
            neg = np.logaddexp(neg, prior[i] + ll + np.log(risk))
        if not np.isfinite(max(pos, neg)):
            continue
        # Add a numerical guard near zero and withhold ties. On a floating
        # boundary, do not promise exact agreement with arbitrary summation.
        high = np.logaddexp(pos, future_yes[k + 1])
        low = np.logaddexp(neg, future_no[k + 1])
        finite = [abs(v) for v in (high, low, pos, neg) if np.isfinite(v)]
        pad = 32 * len(order) * np.finfo(float).eps * max(1.0, *finite)
        if high + pad < neg or pos > low + pad:
            return {"count": k + 1, "challenge": bool(high + pad < neg)}
    if not np.isfinite(max(pos, neg)):
        raise ValueError("All likelihoods vanished")
    return {"count": len(order), "challenge": None}


def retain_cells(log_predictive_lower, log_cell_upper, alpha: float) -> np.ndarray:
    """Simultaneous likelihood-ratio guard with one common predictive density.

    Cell bounds must cover *every* parameter value in each cell. The predictive
    lower bound must lie below a single normalized density fixed before seeing
    the assessment outcomes. A negative-infinite bound retains everything.
    """
    q, sup = np.asarray(log_predictive_lower, float), np.asarray(log_cell_upper, float)
    if (
        not 0 < alpha < 1
        or not sup.size
        or sup.shape[:-1] != q.shape
        or not sup.ndim
        or np.isnan(sup).any()
        or np.isnan(q).any()
        or np.isposinf(q).any()
    ):
        raise ValueError("Need aligned log bounds and a valid exclusion level")
    return sup >= q[..., None] + np.log(alpha)
