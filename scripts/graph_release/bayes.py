"""Specification evidence from model predictions, including uncertain coefficients.

All quantities are conditional on the fitting events, design and exact starts.
The evidence panel must not be used to choose a prior or a prediction bank.
Each row can also be a different simulated repetition of the same design.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, log1p

import numpy as np
from scipy.special import logsumexp, ndtr
from scipy.stats import chi2

from .topology import Clause, Fact


@dataclass(frozen=True)
class Claim:
    """A conjunction of disjunctions, together with optional prohibitions."""

    required: tuple[Clause, ...] = ()
    forbidden: frozenset[Fact] = frozenset()

    def holds(self, support: frozenset[Fact]) -> bool:
        return not self.forbidden & support and all(c & support for c in self.required)


@dataclass(frozen=True)
class Branch:
    """Whitened event means mu + loadings @ z for z ~ standard normal.

    A fixed, potentially nonlinear ODE forecast is represented by zero columns.
    Extra directions can enlarge just the *tested* family, e.g. a verified
    superset of an entire nonlinear branch. They never receive prior density.
    """

    name: str
    support: frozenset[Fact]
    mu: np.ndarray
    loadings: np.ndarray
    envelope: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.mu)
        if (
            not n
            or self.mu.shape != (n,)
            or self.loadings.ndim != 2
            or self.loadings.shape[0] != n
            or not np.isfinite(self.mu).all()
            or not np.isfinite(self.loadings).all()
            or (
                self.envelope is not None
                and (
                    self.envelope.ndim != 2
                    or self.envelope.shape[0] != n
                    or not np.isfinite(self.envelope).all()
                )
            )
        ):
            raise ValueError("Invalid whitened branch")

    def scores(self, observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return marginal log density and an upper bound on best log density.

        The common white-noise normalizer cancels from every comparison. Keep
        *all* left singular vectors, even for a rank-deficient matrix. Extra
        directions only weaken the certificate. No rank threshold is needed.
        """
        obs = np.asarray(observations, float)
        if not obs.ndim or obs.shape[-1] != len(self.mu) or not np.isfinite(obs).all():
            raise ValueError("Invalid evidence dimension or observation")
        d = obs - self.mu
        v, s, _ = np.linalg.svd(self.loadings, full_matrices=False)
        projection = d @ v
        residual = d - projection @ v.T
        rss = np.sum(residual**2, axis=-1)
        penalty = np.log1p(s**2).sum() + np.sum(projection**2 / (1 + s**2), axis=-1)
        marginal = -0.5 * (rss + penalty)
        if self.envelope is not None:
            augmented = np.column_stack((self.loadings, self.envelope))
            q, _ = np.linalg.qr(augmented, mode="reduced")
            rss = np.sum((d - (d @ q) @ q.T) ** 2, axis=-1)
        return marginal, np.maximum(marginal, -0.5 * rss)

    def posterior_predictive(
        self, obs: np.ndarray, future: Branch
    ) -> tuple[Branch, float]:
        """Condition on independent fitting events with the same parameterization."""
        values = np.asarray(obs, float)
        if (
            values.shape != self.mu.shape
            or self.name != future.name
            or self.support != future.support
            or self.loadings.shape[1] != future.loadings.shape[1]
        ):
            raise ValueError("Inconsistent fitting and assessment branches")
        marginal, _ = self.scores(values)
        x = self.loadings
        # Tall QR of the prior-augmented regression avoids normal equations.
        q, r = np.linalg.qr(np.vstack((x, np.eye(x.shape[1]))), mode="reduced")
        z = np.linalg.solve(r, q[: len(values)].T @ (values - self.mu))
        new_mu = future.mu + future.loadings @ z
        new_loading = np.linalg.solve(r.T, future.loadings.T).T
        return Branch(
            self.name, self.support, new_mu, new_loading, future.envelope
        ), float(marginal)


def normalize(log_weights: np.ndarray) -> np.ndarray:
    w = np.asarray(log_weights, float)
    if not w.ndim or w.shape[-1] == 0 or not np.isfinite(w).all():
        raise ValueError("Expected finite log weights")
    return w - logsumexp(w, axis=-1, keepdims=True)


def statement_update(
    log_prior: np.ndarray, truth: np.ndarray, asserted, reliability: float
) -> np.ndarray:
    """Optional single noisy binary statement. Never reuse a prior that includes it."""
    matching = np.asarray(truth) == np.asarray(asserted)[..., None]
    if (
        not 0.5 <= reliability < 1
        or np.asarray(truth).dtype != bool
        or np.asarray(asserted).dtype != bool
        or np.shape(truth) != (np.shape(log_prior)[-1],)
    ):
        raise ValueError("Expected a binary claim and 0.5 <= reliability < 1")
    return normalize(
        log_prior + np.where(matching, log(reliability), log1p(-reliability))
    )


def model_scores(
    bank: tuple[Branch, ...], observations: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if not bank or len({b.name for b in bank}) != len(bank):
        raise ValueError("Need a nonempty, uniquely indexed family")
    marg, upper = zip(*(b.scores(observations) for b in bank), strict=True)
    return np.stack(marg, axis=-1), np.stack(upper, axis=-1)


@dataclass(frozen=True)
class Update:
    log_prior: np.ndarray
    log_mass: np.ndarray
    log_q: np.ndarray
    log_ratio: np.ndarray
    removed: np.ndarray

    def statement(self, truth: np.ndarray) -> dict:
        """Summarize marginal or joint statements. No multiplication of marginals."""
        mask = np.asarray(truth)
        if mask.shape != (self.log_mass.shape[-1],) or mask.dtype != bool:
            raise ValueError("One truth value per eligible model is required")
        both = bool(mask.any() and not mask.all())
        prior = np.exp(logsumexp(self.log_prior[..., mask], axis=-1))
        posterior = np.exp(logsumexp(self.log_mass[..., mask], axis=-1))
        change = None
        if both:

            def odds(a):
                return logsumexp(a[..., mask], axis=-1) - logsumexp(
                    a[..., ~mask], axis=-1
                )

            change = odds(self.log_mass) - odds(self.log_prior)
        return {
            "prior": prior,
            "posterior": posterior,
            "log_bayes_factor": change,
            "both_sides": both,
            "yes_remains": ((~self.removed) & mask).any(axis=-1),
            "no_remains": ((~self.removed) & ~mask).any(axis=-1),
        }

    def mass_removed(self) -> np.ndarray:
        return np.sum(np.where(self.removed, np.exp(self.log_mass), 0.0), axis=-1)


def assess(
    log_prior: np.ndarray,
    marginal: np.ndarray,
    upper: np.ndarray,
    *,
    alpha: float = 0.05,
    outside: np.ndarray | None = None,
    reserve: float = 0.0,
) -> Update:
    """Compare branches jointly to one normalized predictive mixture.

    outside is a *density* on the same scale as marginal, supplied as log values.
    It is a diagnostic alternative only. Its mass is excluded from the named
    bank's reported posterior. With reserve=0 the mixture is the model evidence.
    """
    if not 0 < alpha < 1 or not 0 <= reserve < 1 or (outside is None) != (reserve == 0):
        raise ValueError("Invalid test or outside density weight")
    marginal, upper = np.asarray(marginal, float), np.asarray(upper, float)
    if (
        marginal.shape != upper.shape
        or not np.isfinite([marginal, upper]).all()
        or not marginal.ndim
        or np.shape(log_prior)[-1] != marginal.shape[-1]
        or np.any(marginal > upper)
    ):
        raise ValueError("Invalid branch density or likelihood envelope")
    prior = normalize(log_prior)
    scores = prior + marginal
    log_q = logsumexp(scores, axis=-1)
    if outside is not None:
        if np.shape(outside) != log_q.shape or not np.isfinite(outside).all():
            raise ValueError("Invalid outside predictive density")
        log_q = np.logaddexp(log_q + log1p(-reserve), outside + log(reserve))
    log_ratio = log_q[..., None] - upper
    # Require a positive margin at the threshold. Numerical experiments use
    # double precision and separately check dense control problems.
    removed = log_ratio > -log(alpha) + 1e-10
    return Update(
        np.broadcast_to(prior, scores.shape),
        normalize(scores),
        log_q,
        log_ratio,
        removed,
    )


def family_power(
    distance: float,
    rank: int,
    weight: float,
    alpha: float,
    *,
    mismatch: float = 0.0,
    tail: float = 0.01,
) -> float:
    """Conservative detection power against an affine whitened rival.

    The numerator dominates weight times a unit Gaussian with mean within
    mismatch of the true mean. rank is the fitted subspace dimension.
    """
    if (
        min(distance, mismatch) < 0
        or not np.isfinite([distance, mismatch]).all()
        or type(rank) is not int
        or rank < 0
        or not 0 < weight <= 1
        or not 0 < alpha < 1
        or not 0 < tail < 1
    ):
        raise ValueError("Invalid distance or test policy")
    if distance <= mismatch:
        return 0.0
    allowance = chi2.isf(tail, rank) if rank else 0.0
    margin = distance**2 - mismatch**2 - allowance + 2 * (log(weight) + log(alpha))
    deviation = (distance + mismatch) if margin >= 0 else (distance - mismatch)
    return float(max(0.0, ndtr(margin / (2 * deviation)) - (tail if rank else 0.0)))
