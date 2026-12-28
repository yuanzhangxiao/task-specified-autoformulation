"""Bayesian bounds for absolute adequacy and specificity on one sensor panel."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, gammainc, logsumexp

from .geometry import Panel, Policy, rows
from .testing import check_sd, cutoffs, tails


@dataclass(frozen=True)
class Mixture:
    """Proper Gaussian priors on the full mean. Each row is a weighting.

    Inferences are uniform over the convex hull of these rows. The receipt
    should identify where the centers came from, independently of the data
    to be assessed.
    """

    centers: np.ndarray
    scales: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        x, s, w = self.centers, self.scales, self.weights
        if (
            x.ndim != 2
            or min(x.shape) == 0
            or s.shape != (len(x),)
            or w.ndim != 2
            or not len(w)
            or w.shape[1] != len(x)
        ):
            raise ValueError("Inconsistent Gaussian mixture shapes")
        if (
            not np.isfinite(x).all()
            or not np.isfinite(s).all()
            or np.any(s <= 0)
            or np.any(w < 0)
            or not np.allclose(w.sum(axis=1), 1, atol=1e-13, rtol=0)
        ):
            raise ValueError("Invalid prior centers, scales or probability weights")
        for array in (x, s, w):
            array.setflags(write=False)

    @property
    def log_weights(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.log(self.weights)

    def ceiling(self, panel: Panel, sd: float, policy: Policy) -> float:
        """An optimistic bound on any nominal posterior, before new data."""
        v = self.scales[self.weights.max(axis=0) > 0]
        t = min(sd * (v / np.hypot(sd, v)))
        radius = cutoffs(panel, t, policy)[0]
        return float(gammainc(panel.df[0] / 2, radius / 2))


def centered_prior(
    predictions: np.ndarray,
    center: float,
    unit: float,
    *,
    widths: tuple[float, ...] = (0.05, 0.20),
    target_weights: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> Mixture:
    """Proposed and rival pilot predictions plus an unrestricted broad component."""
    x = np.asarray(predictions, float)
    if x.ndim != 2 or len(x) < 2 or not widths or not target_weights:
        raise ValueError("Need centers for the proposal and at least one rival")
    if not 0 < unit < math.inf:
        raise ValueError("A nonconstant pilot is required")
    k = len(widths)
    weights = []
    for w in target_weights:
        other = (1 - w) / 2
        weights.append(
            [w / k] * k + [other / ((len(x) - 1) * k)] * ((len(x) - 1) * k) + [other]
        )
    return Mixture(
        np.vstack((np.repeat(x, k, axis=0), np.full(x.shape[1], center))),
        unit * np.array([*widths * len(x), 1.0]),
        np.array(weights),
    )


@dataclass(frozen=True)
class Probabilities:
    """Rigorously bracket the intersection. Marginals need no independence."""

    lower: np.ndarray
    upper: np.ndarray
    components: np.ndarray


def component_probabilities(
    panel: Panel,
    means: np.ndarray,
    spread: float,
    policy: Policy,
) -> Probabilities:
    """One isotropic Gaussian per row with a shared positive coordinate SD."""
    panel.require_separation()
    d = panel.distances(means)
    cuts = cutoffs(panel, spread, policy)
    nc = panel.n * (d / spread) ** 2
    prob = np.empty_like(nc)
    prob[:, 0] = tails(cuts[0], panel.df[0], nc[:, 0], upper=False)
    prob[:, 1:] = tails(cuts[1:], panel.df[1:], nc[:, 1:], upper=True)
    # Enclose a ball in the intersection, and apply Bonferroni separately.
    gap = np.maximum(0, panel.margins(d, policy))
    ball = gammainc(panel.n / 2, panel.n * 0.5 * (gap / spread) ** 2)
    lo = np.maximum(ball, 1 - (1 - prob).sum(axis=1))
    return Probabilities(lo, prob.min(axis=1), prob)


def prior_bounds(panel: Panel, prior: Mixture, policy: Policy) -> Probabilities:
    pieces = [
        component_probabilities(panel, m, v, policy)
        for m, v in zip(prior.centers, prior.scales, strict=True)
    ]
    return Probabilities(
        prior.weights @ np.concatenate([p.lower for p in pieces]),
        prior.weights @ np.concatenate([p.upper for p in pieces]),
        prior.weights @ np.vstack([p.components for p in pieces]),
    )


def log_bad_likelihood(
    panel: Panel, distance: np.ndarray, sd: float, rule: Policy
) -> np.ndarray:
    """Exact maximum relative Gaussian likelihood over the complement."""
    check_sd(sd)
    gap = np.maximum(0, panel.margins(distance, rule))
    return -0.5 * panel.n * (gap / sd) ** 2


def contaminated_lower(
    lower: np.ndarray, log_bad_over_z: np.ndarray, epsilon: float
) -> np.ndarray:
    """Add up to epsilon arbitrary prior mass on the same mean space."""
    if epsilon == 0:
        return lower
    if not 0 < epsilon < 1:
        raise ValueError("Invalid outside mass")
    return lower * expit(math.log1p(-epsilon) - math.log(epsilon) - log_bad_over_z)


def tolerable_mass(
    lower: np.ndarray, log_bad_over_z: np.ndarray, q: float
) -> np.ndarray:
    """Largest guaranteed contamination fraction. Zero also for failed claims."""
    if not 0 < q < 1:
        raise ValueError("Invalid threshold")
    with np.errstate(divide="ignore"):
        odds = np.log(np.maximum(0, lower - q)) - math.log(q) - log_bad_over_z
        return np.minimum(expit(odds), np.nextafter(1.0, 0.0))


@dataclass(frozen=True)
class Posterior:
    """Batch rows by prior vertices. Components has a final axis by clause."""

    probability: Probabilities
    log_evidence: np.ndarray
    log_bad: np.ndarray
    robust: np.ndarray
    mass_limit: np.ndarray


def update(
    panel: Panel, prior: Mixture, values: np.ndarray, sd: float, rule: Policy
) -> Posterior:
    """Integrate each Gaussian first, then average with posterior weights."""
    panel.require_separation()
    y = rows(values, panel.n)
    check_sd(sd)
    panel.check_scale(y, min(rule.low, sd))
    if prior.centers.shape[1] != panel.n:
        raise ValueError("Centers and observations must use identical positions")
    pieces = []
    logs = []
    fail = log_bad_likelihood(panel, panel.distances(y), sd, rule)
    for a, v in zip(prior.centers, prior.scales, strict=True):
        h = math.hypot(sd, v)
        t = sd * (v / h)
        m = (sd / h) ** 2 * a + (v / h) ** 2 * y
        component = component_probabilities(panel, m, t, rule)
        pieces.append(component)
        logs.append(
            -panel.n * math.log(h / sd) - 0.5 * np.sum(((y - a) / h) ** 2, axis=1)
        )
    logs = np.stack(logs, axis=1)[:, None, :]
    # Preserve even small log weights, e.g. two copies of the same center.
    active = np.where(prior.weights[None, :, :] > 0, logs, -np.inf)
    base = active.max(axis=2)
    if not (np.isfinite(base).all() and np.isfinite(fail).all()) or base.min() < -1e8:
        raise ArithmeticError("Extreme pilot mismatch or marginal likelihood")
    z = (active - base[:, :, None]) + prior.log_weights[None, :, :]
    offset = logsumexp(z, axis=2)
    total = base + offset
    w = np.exp(z - offset[:, :, None])
    w /= w.sum(axis=2, keepdims=True)
    if not np.allclose(w.sum(axis=2), 1.0, rtol=0, atol=1e-13):
        raise ArithmeticError("Could not normalize mixture probabilities")

    def integrate(field: str) -> np.ndarray:
        return np.einsum(
            "bwc,bc->bw", w, np.stack([getattr(p, field) for p in pieces], axis=1)
        )

    log_ratio = (fail[:, None] - base) - offset
    lo = np.maximum(integrate("lower"), -np.expm1(np.minimum(0, log_ratio)))
    hi = integrate("upper")
    terms = np.einsum("bwc,bck->bwk", w, np.stack([p.components for p in pieces], 1))
    if (
        np.any(lo > hi + 1e-9)
        or np.any(hi > 1 + 1e-12)
        or not np.isfinite(lo + hi).all()
    ):
        raise ArithmeticError("Inconsistent posterior bounds")
    # Small outward guard for floating-point evaluation, not interval arithmetic.
    lo = np.maximum(0, np.minimum(lo, hi) - 1e-12)
    hi = np.minimum(1, hi + 1e-12)
    return Posterior(
        Probabilities(lo, hi, np.clip(terms, 0, 1)),
        total,
        fail,
        contaminated_lower(lo, log_ratio, rule.contamination),
        tolerable_mass(lo, log_ratio, rule.threshold),
    )
