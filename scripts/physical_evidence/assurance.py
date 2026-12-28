"""Sharper power certificates from simultaneous Gaussian projection bounds."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammainc, logsumexp
from scipy.stats import chi, ncx2

from . import bayes, design, testing
from .geometry import Instrument, Panel, Policy, norm, rows


def radii(
    df: np.ndarray, center_norm: np.ndarray, sd: np.ndarray, tail: float, *, upper: bool
) -> np.ndarray:
    """One-sided Euclidean norm bounds, with a triangle fallback for extremes."""
    k, d, s = np.broadcast_arrays(df, center_norm, sd)
    if not (0 < tail < 0.5 and np.all(s > 0) and np.isfinite(d + s).all()):
        raise ValueError("Invalid radius arguments")
    delta = chi.isf(tail, k) * s
    bound = d + delta if upper else np.maximum(0, d - delta)
    ok = d / s < 1e3
    if np.any(ok):
        law = ncx2.isf if upper else ncx2.ppf
        cut = law(tail, k[ok], (d[ok] / s[ok]) ** 2)
        bound[ok] = s[ok] * np.sqrt(cut)
    if not np.isfinite(bound).all():
        raise ArithmeticError("Could not evaluate a projection quantile")
    return bound


def _unfavorable(
    panel: Panel,
    mu: np.ndarray,
    sd: np.ndarray,
    tail: float,
) -> np.ndarray:
    """Upper bound for the proposed residual, lower bounds for all rivals."""
    d = panel.distances(mu)
    s = sd[:, None] / math.sqrt(panel.n)
    df = panel.df
    return np.column_stack(
        (
            radii(df[0], d[:, 0], s[:, 0], tail, upper=True),
            radii(df[1:], d[:, 1:], s, tail, upper=False),
        )
    )


def _supports(
    prior: bayes.Mixture,
    lower: np.ndarray,
    log_lo: np.ndarray,
    log_hi: np.ndarray,
    log_bad: float,
    rule: Policy,
) -> bool:
    """Can even the worst simultaneous posterior ratios clear the threshold?"""
    q = rule.threshold + 2e-12
    good = lower > q
    if not good.any():
        return False
    with np.errstate(divide="ignore"):
        plus = prior.log_weights[:, good] + log_lo[good] + np.log(lower[good] - q)
        minus = prior.log_weights[:, ~good] + log_hi[~good] + np.log(q - lower[~good])
    against = logsumexp(minus, axis=1)
    if rule.contamination:
        eps = rule.contamination
        against = np.logaddexp(against, math.log(q * eps / (1 - eps)) + log_bad)
    return bool(np.all(logsumexp(plus, axis=1) > against + 1e-8))


def robust_ceiling(
    panel: Panel, prior: bayes.Mixture, mean: np.ndarray, sd: float, rule: Policy
) -> float:
    """Necessary margin imposed by a worst-case outside component.

    Except on a joint tail of size delta, upper bound Z by lower-bounding
    distances to each prior center. An endorsement then requires this much
    room to the nearest failing mean even at nominal probability one.
    """
    eps = rule.contamination
    if eps == 0:
        return 1.0
    m, n = prior.centers.shape
    gap0 = math.log1p(-rule.threshold) - math.log(rule.threshold)
    gap0 += math.log1p(-eps) - math.log(eps)
    center = norm(prior.centers - mean)
    h = np.hypot(sd, prior.scales)
    d = panel.distances(mean)[0]
    nc = n * (d / sd) ** 2
    volume = -n * np.log(h / sd)
    bound = 1.0
    for tail in (0.0, 0.0001, 0.001, 0.01, 0.02, 0.05, 0.1):
        log_z = volume
        if tail:
            lower = radii(n, center, sd, tail / m, upper=False)
            log_z = volume - 0.5 * (lower / h) ** 2
        limit = float(logsumexp(prior.log_weights + log_z, axis=1).min()) + gap0
        if limit >= 0:
            continue
        radius = sd * math.sqrt(-2 * limit / n)
        if radius >= rule.low:
            bound = min(bound, tail)
            continue
        cuts = testing.cutoffs(
            panel,
            sd,
            Policy(rule.tolerance, rule.alpha, rule.threshold, rule.bias + radius),
        )
        target = testing.tails(cuts[0], panel.df[0], nc[0], upper=False)
        rivals = testing.tails(cuts[1:], panel.df[1:], nc[1:], upper=True)
        bound = min(bound, tail + float(min(target, rivals.min())))
    return bound


def sufficient(
    panel: Panel,
    prior: bayes.Mixture,
    mean: np.ndarray,
    sd: float,
    rule: Policy,
    goal: float,
    guard_lower: float,
    *,
    anchor: int | None = None,
    share: float = 0.0,
) -> bool:
    """Certify the requested joint power at one specified true mean.

    Bound random component evidence, posterior marginals, and best
    likelihood of a violation together. No cross-term independence is needed.
    """
    if guard_lower <= goal + design.DOMAIN_RISK:
        return False
    m, n = prior.centers.shape
    # Each posterior component has one distance per space and two
    # likelihood bounds. The observed vector also gets one bound per space.
    budget = guard_lower - goal - design.DOMAIN_RISK
    if not 0 <= share < 1 or (anchor is not None and not (share and 0 <= anchor < m)):
        raise ValueError("Invalid risk allocation")
    tail = budget * (1 - share) / ((m + 1) * len(panel.spaces) + 2 * m)
    if tail < 1e-12:
        return False
    h = np.hypot(prior.scales, sd)
    t = sd * (prior.scales / h)
    w = (prior.scales / h) ** 2
    a = (sd / h[:, None]) ** 2 * prior.centers + w[:, None] * mean
    # Posterior center conditional on the measurement is random in planning.
    worst = _unfavorable(panel, np.vstack([mean, a]), sd * np.r_[1.0, w], tail)
    # Passing the test already bounds the observed target residual. Carry
    # this information into all posterior centers, without conditioning
    # on the test to set a new coverage probability.
    target_space = panel.spaces[0]
    crit = ncx2.ppf(rule.alpha, target_space.df, testing.cutoffs(panel, sd, rule)[0])
    observed_cap = sd * math.sqrt(crit / n)
    worst[0, 0] = min(worst[0, 0], observed_cap)
    residual = target_space.distance(prior.centers)
    worst[1:, 0] = np.minimum(worst[1:, 0], w * observed_cap + (1 - w) * residual)
    d = worst[1:]
    nc = n * (d / t[:, None]) ** 2
    cut = np.vstack([testing.cutoffs(panel, v, rule) for v in t])
    df = panel.df
    target = testing.tails(cut[:, 0], df[0], nc[:, 0], upper=False)
    rivals = testing.tails(cut[:, 1:], df[1:], nc[:, 1:], upper=True)
    gap = np.maximum(0, panel.margins(d, rule))
    lower = np.maximum(
        target - (1 - rivals).sum(axis=1), gammainc(n / 2, 0.5 * n * (gap / t) ** 2)
    )
    # Each relative likelihood decreases with distance to its pilot prediction.
    center = norm(mean - prior.centers)
    hi = radii(n, center, sd, tail, upper=True)
    lo = radii(n, center, sd, tail, upper=False)
    volume = -n * np.log(h / sd)
    zlo = volume - 0.5 * (hi / h) ** 2
    zhi = volume - 0.5 * (lo / h) ** 2
    bad = float(bayes.log_bad_likelihood(panel, worst[:1], sd, rule)[0])
    if anchor is not None:
        # Keep one favorable term. Divide the entire odds inequality by
        # its likelihood. A shared center means its distance cannot be
        # simultaneously large in this term and small in a rival term.
        if lower[anchor] <= rule.threshold + 2e-12:
            return False
        in_space = norm((mean - prior.centers[[anchor]]) @ target_space.u)
        bound = radii(
            target_space.rank, in_space, sd, min(0.49, budget * share), upper=True
        )[0]
        off_space = math.sqrt(n) * (observed_cap + residual[anchor])
        cap = min(hi[anchor], math.hypot(bound, off_space))
        base = volume[anchor] - 0.5 * (cap / h[anchor]) ** 2
        zlo[:] = -np.inf
        zlo[anchor] = 0
        zhi -= base
        bad -= base
        same = (prior.centers == prior.centers[anchor]).all(axis=1)
        zhi[same] = (
            volume[same]
            - volume[anchor]
            + 0.5 * np.maximum(0.0, (cap / h[anchor]) ** 2 - (cap / h[same]) ** 2)
        )
    return _supports(prior, lower, zlo, zhi, bad, rule)


def bracket(
    panel: Panel,
    prior: bayes.Mixture,
    mean: np.ndarray,
    device: Instrument,
    rule: Policy,
    goal: float,
    cap: int,
) -> dict:
    """Find the first unexcluded and first certified integer repeat counts."""
    panel.require_separation()
    mu = rows(mean, panel.n)
    if len(mu) != 1 or type(cap) is not int or cap < 1 or not rule.alpha < goal < 1:
        raise ValueError("Invalid prospect or search range")
    d = panel.distances(mu)
    gap = float(panel.margins(d, rule)[0])
    start = design.required_repeats(panel.n, gap, device, rule.alpha, goal)
    result = {
        "binary_floor": start,
        "margin": gap,
        "cap": cap,
        "goal": goal,
        "first_possible": None,
        "first_sufficient": None,
        "basis": None,
        "previous_ceiling": None,
    }
    if start is None or start > cap:
        return result
    for r in range(start, cap + 1):
        info = design.plan(panel, prior, mu, device, r, rule)
        limit = min(
            info.combined_upper,
            robust_ceiling(panel, prior, mu[0], info.effective_sd, rule),
        )
        if limit < goal - 1e-10:
            if result["first_possible"] is None:
                result["previous_ceiling"] = limit
            continue
        if result["first_possible"] is None:
            result["first_possible"] = r
        if info.combined_lower > goal + 1e-10:
            return result | {"first_sufficient": r, "basis": "ball"}
        if sufficient(
            panel, prior, mu[0], info.effective_sd, rule, goal, info.guard.lower
        ):
            return result | {"first_sufficient": r, "basis": "projections"}
        if not rule.contamination and info.guard.lower > goal:
            for i in np.argsort(norm(prior.centers - mu)):
                for share in (0.8, 0.5, 0.95):
                    if sufficient(
                        panel,
                        prior,
                        mu[0],
                        info.effective_sd,
                        rule,
                        goal,
                        info.guard.lower,
                        anchor=int(i),
                        share=share,
                    ):
                        return result | {
                            "first_sufficient": r,
                            "basis": "shared_center",
                            "component": int(i),
                            "share": share,
                        }
    return result
