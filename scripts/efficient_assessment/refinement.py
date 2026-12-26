"""Adaptive Gaussian scoring with a uniform posterior error certificate.

A graph with an identical predictive law retains its conditional prior share.
The search can skip a distance, never a hypothesis or its prior probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import chi2

from scripts.competing_hypotheses.prospective import Projection


@dataclass(frozen=True)
class Menu:
    """One row per distinct projected prediction. Inverse maps all original labels."""

    means: np.ndarray
    mass: np.ndarray
    inverse: np.ndarray
    within: np.ndarray
    shared: int
    basis: np.ndarray

    @classmethod
    def prepare(
        cls, g: Projection, prior: np.ndarray, noise: float, *, project: bool = True
    ) -> Menu:
        if (
            g.directions.ndim != 2
            or len(g.directions) == 0
            or g.shared < 0
            or not np.isfinite(noise)
            or noise <= 0
            or not np.isfinite(g.directions).all()
            or prior.shape != (len(g.directions),)
            or not np.isfinite(prior).all()
            or np.any(prior <= 0)
            or not np.isclose(np.sum(prior), 1.0, rtol=1e-12, atol=1e-14)
            or sorted(i for group in g.aliases for i in group)
            != list(range(len(prior)))
            or not all(g.aliases)
        ):
            raise ValueError(
                "Incompatible predictions, aliases, prior or observation law"
            )
        inverse = np.empty(len(prior), int)
        for j, ids in enumerate(g.aliases):
            inverse[list(ids)] = j
        mu = g.directions[[ids[0] for ids in g.aliases]]
        if not np.array_equal(mu[inverse], g.directions):
            raise ValueError("Claims share a group but differ in predictions")
        means = mu / noise
        if not np.isfinite(means).all():
            raise ArithmeticError("Cannot whiten predictive means")
        mass = np.bincount(inverse, weights=prior)
        k, r = means.shape
        d = min(2, r // 4)
        if not project or not d or r * (2 * d + 1) + k * (d + 1) >= r * k:
            basis = np.empty((r, 0))
        else:
            matrix = (means - mass @ means) * np.sqrt(mass[:, None])
            basis = np.linalg.svd(matrix, full_matrices=False)[2][:d].T
            if not np.allclose(basis.T @ basis, np.eye(d), rtol=0, atol=1e-12):
                raise ArithmeticError("Unstable discriminating projection")
        return cls(means, mass, inverse, prior / mass[inverse], g.shared, basis)


@dataclass(frozen=True)
class Answer:
    """survives is exact. error bounds every event probability simultaneously."""

    probabilities: np.ndarray
    survives: np.ndarray
    error: np.ndarray
    mandatory: np.ndarray
    full: np.ndarray
    work: np.ndarray


def interval(menu: Menu, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cover all squared distances by the triangle and reverse triangle inequalities."""
    p = menu.basis
    r = len(p)

    def parts(x):
        head = x @ p
        tail = np.linalg.norm(x - head @ p.T, axis=1)
        return head, tail, np.sum(x * x, axis=1)

    a, b, c = parts(y)
    u, v, w = parts(menu.means)
    head = np.sum((a[:, None, :] - u[None, :, :]) ** 2, axis=2)
    small = head + (b[:, None] - v) ** 2
    large = head + (b[:, None] + v) ** 2
    guard = 256 * np.finfo(float).eps * (r + 1) * (1 + c[:, None] + w)
    if not np.isfinite(large + guard).all():
        raise ArithmeticError("Nonfinite distance calculation")
    return np.maximum(0.0, small - guard), large + guard


def _expand(
    menu: Menu, log_mass: np.ndarray, alive: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return softmax(log_mass, axis=1)[:, menu.inverse] * menu.within, alive[
        :, menu.inverse
    ]


def _full(menu: Menu, y: np.ndarray, common: np.ndarray, threshold: float) -> Answer:
    """Simple vectorized exact baseline. Bound temporary memory at larger K."""
    k, r = menu.means.shape
    n = len(y)
    block = max(1, 2_000_000 // max(1, k * r))
    sq = np.empty((n, k))
    for start in range(0, n, block):
        x = y[start : start + block]
        sq[start : start + block] = np.sum((x[:, None, :] - menu.means) ** 2, axis=2)
    if not np.isfinite(sq).all():
        raise ArithmeticError("Nonfinite distance")
    alive = common[:, None] & (
        (chi2.sf(sq, r) >= threshold) if r else np.ones_like(sq, bool)
    )
    dist = np.full(n, k if r else 0, int)
    return Answer(
        *_expand(menu, np.log(menu.mass) - 0.5 * sq, alive),
        np.zeros(n),
        np.zeros(n, int),
        dist,
        r * dist,
    )


def _schedule(low, high, mandatory, rng):
    """Order by unresolved likelihood width, or a uniform random permutation."""
    if rng is None:
        with np.errstate(divide="ignore"):
            priority = high + np.log(-np.expm1(low - high))
    else:
        priority = rng.random(low.shape)
    # Stable sort visits every remaining zero-width item before already exact items.
    priority = np.where(mandatory, -np.inf, np.maximum(priority, -np.finfo(float).max))
    return np.argsort(-priority, axis=1, kind="stable")


def _suffix(logw, mandatory, order):
    values = np.take_along_axis(np.where(mandatory, -np.inf, logw), order, axis=1)
    total = np.logaddexp.accumulate(values[:, ::-1], axis=1)[:, ::-1]
    return np.column_stack([total, np.full(len(total), -np.inf)])


def assess(
    menu: Menu,
    y: np.ndarray,
    orthogonal: np.ndarray,
    *,
    alpha: float,
    epsilon: float,
    random: np.random.Generator | None = None,
) -> Answer:
    """Refine uncertain survival indicators before posterior terms.

    The remaining lower likelihoods are normalized after their sum reaches
    1-epsilon times the upper sum. Exact indicator refinement never depends
    on posterior odds. This separation matters for a low-prior competitor.
    """
    n = len(y)
    k, r = menu.means.shape
    if (
        not 0 < alpha < 1
        or not 0 <= epsilon < 1
        or n == 0
        or y.shape != (n, r)
        or orthogonal.shape != (n,)
        or np.any(orthogonal < 0)
        or not np.isfinite(y).all()
        or not np.isfinite(orthogonal).all()
        or (not menu.shared and np.any(orthogonal))
    ):
        raise ValueError("Invalid Gaussian measurements or tolerance")
    threshold = alpha / 2
    common = (
        chi2.sf(orthogonal, menu.shared) >= threshold
        if menu.shared
        else np.ones(n, bool)
    )
    d = menu.basis.shape[1]
    if not d or epsilon <= 1e-11:
        return _full(menu, y, common, threshold)
    a, b = interval(menu, y)
    # For enormous log weights, avoid testing a small *difference* of large sums.
    # Scores are still evaluated in the same coordinates as the complete baseline.
    if np.max(b) > 1e12 or not np.isfinite(chi2.isf(threshold, r)):
        return _full(menu, y, common, threshold)
    cutoff = chi2.isf(threshold, r)
    mandatory = common[:, None] & (a <= cutoff) & (b >= cutoff)
    alive = common[:, None] & (b < cutoff)
    pi = np.log(menu.mass)
    # Shift every log weight in a row by the same amount for numerical stability.
    shift = a.min(axis=1)
    low = pi - 0.5 * (b - shift[:, None])
    high = pi - 0.5 * (a - shift[:, None])

    def refine(rows, cols):
        # Only these row / candidate pairs get a complete prediction comparison.
        width = max(1, 2_000_000 // r)
        for start in range(0, len(rows), width):
            ii, jj = rows[start : start + width], cols[start : start + width]
            dist = np.sum((y[ii] - menu.means[jj]) ** 2, axis=1)
            if np.any(dist < a[ii, jj]) or np.any(dist > b[ii, jj]):
                raise ArithmeticError("Projection failed to cover a revealed distance")
            low[ii, jj] = high[ii, jj] = pi[jj] - 0.5 * (dist - shift[ii])
            alive[ii, jj] = common[ii] & (chi2.sf(dist, r) >= threshold)
        return low[rows, cols]

    refine(*np.nonzero(mandatory))
    needed = mandatory.sum(axis=1)
    count = needed.copy()
    order = _schedule(low, high, mandatory, random)
    exact = logsumexp(np.where(mandatory, low, -np.inf), axis=1)
    left = _suffix(low, mandatory, order)
    right = _suffix(high, mandatory, order)
    rows = np.arange(n)
    allowance = np.log1p(-(epsilon - 1e-11))
    for step in range(k):
        lo = np.logaddexp(exact[rows], left[rows, step])
        hi = np.logaddexp(exact[rows], right[rows, step])
        rows = rows[(lo - hi < allowance) & (count[rows] < k)]
        if not len(rows):
            break
        weights = refine(rows, order[rows, step])
        count[rows] += 1
        exact[rows] = np.logaddexp(exact[rows], weights)
    log_ratio = logsumexp(low, axis=1) - logsumexp(high, axis=1)
    cert = np.clip(-np.expm1(log_ratio), 0.0, 1.0)
    if np.any(cert > epsilon):
        raise ArithmeticError("Posterior tolerance not reached")
    return Answer(
        *_expand(menu, low, alive),
        cert,
        needed,
        count,
        r * (1 + 2 * d) + k * (d + 1) + r * count,
    )
