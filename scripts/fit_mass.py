"""Bound the cost of skipping whole deterministic recovery calls.

The caller commits one initial prediction and one deterministic fit per variant.
The supplied upper bounds must cover every possible fit, including fallback.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import expit, logsumexp, softmax


def scan(
    start: np.ndarray,
    upper: np.ndarray,
    log_weights: np.ndarray,
    score: Callable[[int], float],
    epsilon: float,
) -> dict:
    """Score starts first. Only request refits while omitted mass can matter.

    The prior splits each variant's weight equally between its two slots.
    Return the actual log Z and log R in the same likelihood units.
    """
    start, upper, prior = (np.asarray(x, float) for x in (start, upper, log_weights))
    if (
        not 0 <= epsilon < 1
        or start.ndim != 1
        or not start.size
        or any(
            a.shape != start.shape or not np.isfinite(a).all()
            for a in (start, upper, prior)
        )
        or np.any(start > upper)
    ):
        raise ValueError("Expected aligned finite scores and valid upper bounds")
    prior = prior - logsumexp(prior) - np.log(2)
    caps = prior + upper
    order = np.argsort(-caps, kind="stable")
    rest = np.r_[np.logaddexp.accumulate(caps[order][::-1])[::-1], -np.inf]
    z = logsumexp(prior + start)
    cutoff = np.log(epsilon) - np.log1p(-epsilon) if epsilon else -np.inf
    k = 0
    while k < len(order) and rest[k] - z >= cutoff - 1e-10:
        j = int(order[k])
        actual = float(score(j))
        if not np.isfinite(actual) or actual > upper[j]:
            raise ValueError("Refit exceeds its asserted likelihood bound")
        z = np.logaddexp(z, prior[j] + actual)
        k += 1
    return {
        "queried": order[:k].tolist(),
        "skipped": order[k:].tolist(),
        "log_z": float(z),
        "log_r": float(rest[k]) if k < len(order) else None,
        "bound": float(expit(rest[k] - z)),
    }


def assess(
    start: np.ndarray,
    upper: np.ndarray,
    log_weights: np.ndarray,
    initial_labels: np.ndarray,
    recover: Callable[[int], tuple[float, np.ndarray]],
    epsilon: float,
) -> dict:
    """Calculate a joint probability and marginals using only requested fits."""
    initial = np.asarray(initial_labels)
    if (
        initial.ndim != 2
        or len(initial) != len(start)
        or not initial.shape[1]
        or initial.dtype != bool
    ):
        raise ValueError("Expected one Boolean claim vector per starting model")
    observations = list(initial)
    weighted = list(np.asarray(log_weights) + start)

    def query(index):
        ll, labels = recover(index)
        labels = np.asarray(labels)
        if labels.shape != initial.shape[1:] or labels.dtype != bool:
            raise ValueError("Expected a Boolean vector of recovered claims")
        observations.append(labels)
        weighted.append(log_weights[index] + ll)
        return ll

    record = scan(start, upper, log_weights, query, epsilon)
    events = np.column_stack((np.all(observations, axis=1), observations))
    p = np.clip(softmax(weighted) @ events, 0, 1)
    delta = record["bound"]
    return record | {
        "p_evaluated": p.tolist(),
        "lower": ((1 - delta) * p).tolist(),
        "upper": ((1 - delta) * p + delta).tolist(),
    }


def verify(
    candidate: dict,
    log_weights: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """Independent exhaustive comparison. This function cannot authorize a skip."""
    n = len(log_weights)
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    if (
        labels.dtype != bool
        or labels.ndim != 2
        or len(labels) != 2 * n
        or scores.shape != (2 * n,)
        or not np.isfinite(scores).all()
        or sorted(candidate["queried"] + candidate["skipped"]) != list(range(n))
    ):
        raise ValueError("Inconsistent replay")
    exact = np.repeat(log_weights, 2) + scores
    present = np.ones(len(scores), bool)
    present[2 * np.asarray(candidate["skipped"], int) + 1] = False
    log_z = logsumexp(exact[present]) - logsumexp(np.repeat(log_weights, 2))
    full = softmax(exact)
    truncated = softmax(np.where(present, exact, -np.inf))
    omitted = float(full[~present].sum())
    events = np.column_stack((labels.all(axis=1), labels))
    p = full @ events
    q = truncated @ events
    error = float(abs(p - q).max())
    if (
        abs(log_z - candidate["log_z"]) > 1e-8
        or omitted > candidate["bound"] + 1e-10
        or error > omitted + 1e-10
    ):
        raise ValueError("Posterior replay exceeds certificate")
    if "p_evaluated" in candidate:
        if (
            not np.allclose(candidate["p_evaluated"], q, rtol=0, atol=1e-10)
            or (p < np.asarray(candidate["lower"]) - 1e-10).any()
            or (p > np.asarray(candidate["upper"]) + 1e-10).any()
        ):
            raise ValueError("Exhaustive probability outside assessed interval")
        q = np.asarray(candidate["p_evaluated"])
        error = float(abs(p - q).max())
    return candidate | {
        "actual_mass": omitted,
        "largest_error": error,
        "p_evaluated": q.tolist(),
        "p_full": np.clip(p, 0, 1).tolist(),
    }
