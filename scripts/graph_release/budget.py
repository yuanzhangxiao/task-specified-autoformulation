"""Bound unresolved joint posterior mass and skip costly family evaluations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, log

import numpy as np
from scipy.special import logsumexp

from .bayes import normalize


def partition_upper(y: np.ndarray, groups: np.ndarray) -> float:
    """Relax a graph to independent unknown Gaussian means per equality group.

    Supply a vector of standardized observations with constant known noise
    scale within each group. Groups must be chosen from design and graph only.
    """
    x = np.asarray(y, float)
    g = np.asarray(groups)
    if (
        x.ndim != 1
        or x.size == 0
        or x.shape != g.shape
        or g.dtype.kind not in "iu"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid group geometry")
    _, idx = np.unique(g, return_inverse=True)
    centers = np.bincount(idx, weights=x) / np.bincount(idx)
    residual = x - centers[idx]
    return -0.5 * float(residual @ residual)


@dataclass(frozen=True)
class BudgetResult:
    """All values in log units except masses and statement limits."""

    evaluated: tuple[int, ...]
    status: str
    log_z: float
    log_r: float | None
    tv_bound: float
    intervals: tuple[tuple[float, float], ...]
    excluded: tuple[int, ...]


def _share(a, b) -> float:
    """a/(a+b) with log arguments. Call only when a+b is positive."""
    return float(np.exp(a - np.logaddexp(a, b)))


def bounded_search(
    log_prior: np.ndarray,
    log_upper: np.ndarray,
    score: Callable[[int], float],
    claims: tuple[np.ndarray, ...],
    *,
    tolerance: float,
    alpha: float = 0.05,
    calls: int | None = None,
    require_exclusion: bool = False,
) -> BudgetResult:
    """Evaluate highest potential mass, retaining a simultaneous certificate.

    A likelihood envelope must dominate both the marginal and every parameter's
    likelihood to justify exclusions. Missing families still contribute to R.
    """
    prior = normalize(log_prior)
    cap = np.asarray(log_upper, float)
    if (
        prior.ndim != 1
        or cap.shape != prior.shape
        or not np.isfinite(cap).all()
        or not 0 <= tolerance < 1
        or not 0 < alpha < 1
        or any(c.shape != cap.shape or c.dtype != bool for c in claims)
        or (calls is not None
        and (type(calls) is not int or calls < 1))
    ):
        raise ValueError("Invalid search inputs")
    n = len(cap)
    order = np.argsort(-(cap + prior), kind="stable")
    unexplored = np.logaddexp.accumulate((cap + prior)[order[::-1]])[::-1]
    optimistic = np.maximum.accumulate(cap[order[::-1]])[::-1]
    values = np.full(n, -np.inf)
    z = -np.inf
    count = 0
    reason = "exhaustive"
    for k, i in enumerate(order):
        if k:
            if _share(unexplored[k], z) <= tolerance and (
                not require_exclusion or z - optimistic[k] > -log(alpha) + 1e-10
            ):
                reason = "certified"
                break
            if calls is not None and k >= calls:
                reason = "budget"
                break
        m = score(int(i))
        if not isfinite(m) or m > cap[i] + 1e-9:
            raise ValueError("Score violates supplied likelihood envelope")
        values[i] = prior[i] + m
        z = float(np.logaddexp(z, values[i]))
        count += 1
    remaining = np.where(np.isfinite(values), -np.inf, cap + prior)
    limits = []
    for c in claims:
        a, b = logsumexp(values[c]), logsumexp(values[~c])
        u, v = logsumexp(remaining[c]), logsumexp(remaining[~c])
        limits.append((_share(a, np.logaddexp(b, v)), _share(np.logaddexp(a, u), b)))
    excluded = tuple(int(i) for i in np.flatnonzero(z - cap > -log(alpha) + 1e-10))
    r = float(logsumexp(remaining)) if count < n else None
    return BudgetResult(
        tuple(int(i) for i in order[:count]),
        reason,
        z,
        r,
        0.0 if r is None else _share(r, z),
        tuple(limits),
        excluded,
    )
