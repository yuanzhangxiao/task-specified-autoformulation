"""Power planning for a fixed sensor panel. No search through assessment values."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import chi, chi2, ncx2

from .bayes import Mixture, prior_bounds
from .geometry import Instrument, Panel, Policy, norm, rows
from .testing import Power, test_power

# Reserve a small part of the error budget for unusual instrument draws.
DOMAIN_RISK = 1e-10


def spherical_ceiling(k: int, radius: float, alpha: float) -> float:
    """Best power against a surrounding sphere of bad means in k dimensions.

    Radius is a Euclidean distance in standard error units. The upper bound
    follows by using the uniform mixture on that sphere as one simple null.
    """
    if type(k) is not int or k < 1 or not 0 <= radius < math.inf or not 0 < alpha < 1:
        raise ValueError("Invalid spherical test")
    if radius > 1e4:
        return 1.0
    cut = ncx2.ppf(alpha, k, radius**2)
    answer = float(chi2.cdf(cut, k))
    if not math.isfinite(answer):
        raise ArithmeticError("Unresolved power calculation")
    return answer


def any_rule_ceiling(panel: Panel, d: np.ndarray, sd: float, rule: Policy) -> float:
    """Upper bound for any level-alpha decision at this proposed mean.

    The null includes arbitrary sensor means that fail the stated claim.
    The spherical comparison exploits the unknown residual direction.
    """
    gap = float(panel.margins(d[None, :], rule)[0])
    if gap <= 0:
        return rule.alpha
    size = math.sqrt(panel.n) / sd
    ans = float(ndtr(size * gap + ndtri(rule.alpha)))
    k = panel.spaces[0].df
    # A sphere about the prospective mean of radius tau + d_T lies
    # outside the target tube, even for a small nonzero target residual.
    ans = min(ans, spherical_ceiling(k, size * (rule.low + d[0]), rule.alpha))
    if k > 1:
        # The slice orthogonal to the residual allows a smaller radius.
        height = math.sqrt(rule.low - d[0]) * math.sqrt(rule.low + d[0])
        ans = min(ans, spherical_ceiling(k - 1, size * height, rule.alpha))
    return ans


def required_repeats(
    n: int, gap: float, device: Instrument, alpha: float, power: float
) -> int | None:
    """Necessary binary bound. None if even infinite repetitions cannot help."""
    if (
        type(n) is not int
        or n < 1
        or not math.isfinite(gap)
        or not 0 < alpha < power < 1
    ):
        raise ValueError("Invalid binary design")
    if gap <= 0:
        return None
    z = float(ndtri(power) - ndtri(alpha))
    cap = n * (gap / (device.sd * z)) ** 2
    if cap >= 1:
        return 1
    if cap <= device.rho:
        return None
    return math.ceil((1 - device.rho) / (cap - device.rho))


def _lower_log_evidence(prior: Mixture, mean: np.ndarray, sd: float, b: float) -> float:
    """Lower bound relative to a saturated Gaussian fit on an RMS error ball."""
    v = np.hypot(sd, prior.scales)
    radius = norm(prior.centers - mean) + math.sqrt(len(mean)) * b
    log_z = -len(mean) * np.log(v / sd) - 0.5 * (radius / v) ** 2
    return float(logsumexp(prior.log_weights + log_z, axis=1).min())


def _check_domain(
    panel: Panel, prior: Mixture, mean: np.ndarray, sd: float, rule: Policy
) -> None:
    """Keep the planned high-probability ball inside the evaluator's domain.

    These checks cover explicit numerical cutoffs. They do not certify
    floating-point arithmetic or third-party special functions.
    """
    n = panel.n
    radius = sd * float(chi.isf(DOMAIN_RISK, n))
    bound = float(abs(mean).max()) + radius
    v = float(prior.scales.min())
    t = sd * (v / math.hypot(sd, v))
    if (
        not 1e-200 < t <= sd < 1e200
        or not np.isfinite(bound)
        or bound > 0.9999e10 * min(rule.low, sd)
        or math.sqrt(n) * (rule.high / t + 1) + 10 >= 1e4
        or _lower_log_evidence(prior, mean, sd, radius / math.sqrt(n)) < -9.999e7
    ):
        raise ArithmeticError("Requested power outside the numerical domain")
    # This is a fixed part of the public receipt with its own numerical limits.
    prior_bounds(panel, prior, rule)


def guaranteed_power(
    prior: Mixture,
    mean: np.ndarray,
    gap: float,
    sd: float,
    rule: Policy,
    test_lower: float,
) -> float:
    """Sufficient lower bound on the probability of clearing both gates.

    On an RMS error ball of radius b use the largest possible likelihood
    outside the claim and the smallest mixture evidence. Invert for the
    largest certified radius by bisection, then intersect with the test.
    No assumption of independence between these two gates is used.
    """
    if gap <= 0 or test_lower == 0:
        return 0.0
    n = len(mean)
    limit = math.log1p(-rule.threshold - 2e-12) + math.log1p(-rule.contamination)
    lo, hi = 0.0, gap
    for _ in range(40):
        b = 0.5 * (lo + hi)
        log_fail = -0.5 * n * ((gap - b) / sd) ** 2
        if log_fail - _lower_log_evidence(prior, mean, sd, b) < limit - 1e-9:
            lo = b
        else:
            hi = b
    prob = float(chi.cdf(math.sqrt(n) * lo / sd, n))
    if not math.isfinite(prob):
        raise ArithmeticError("Unresolved Gaussian ball")
    return max(0.0, prob + test_lower - 1)


@dataclass(frozen=True)
class Plan:
    """Necessary and sufficient inequalities, conditional on the specified mean."""

    repeats: int
    effective_sd: float
    any_level_test_upper: float
    guard: Power
    posterior_maximum: float
    combined_lower: float
    combined_upper: float


def plan(
    panel: Panel,
    prior: Mixture,
    mean: np.ndarray,
    device: Instrument,
    repeats: int,
    rule: Policy,
) -> Plan:
    """Evaluate one fixed alternative budget, without looking at a sensor draw."""
    panel.require_separation()
    mu = rows(mean, panel.n)
    if len(mu) != 1 or prior.centers.shape[1] != panel.n:
        raise ValueError("Need one prospective vector matching the panel and prior")
    panel.check_scale(mu, rule.low)
    d = panel.distances(mu)
    gap = float(panel.margins(d, rule)[0])
    s = device.effective(repeats)
    _check_domain(panel, prior, mu[0], s, rule)
    bound = any_rule_ceiling(panel, d[0], s, rule)
    guard = test_power(panel, d[0], s, rule)
    posterior_max = prior.ceiling(panel, s, rule)
    upper = min(bound, guard.upper) if posterior_max >= rule.threshold else 0.0
    lower = guaranteed_power(prior, mu[0], gap, s, rule, guard.lower)
    if lower > upper + 1e-9:
        raise ArithmeticError("Inconsistent power bounds")
    return Plan(
        repeats,
        s,
        bound,
        guard,
        posterior_max,
        max(0.0, min(lower, upper) - DOMAIN_RISK),
        upper,
    )
