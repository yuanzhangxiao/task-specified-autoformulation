"""Verify partial Bayesian scoring against the complete two-pulse control."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import log_softmax, logsumexp

from scripts.diagnosis_controls import DESIGNS, SEED, _whiten
from scripts.mechanism_controls import LENGTH, RELIABILITY, SIGMA, TIME, _bank, _means
from scripts.search_certificate import bounded_scan, decision_scan, retain_cells

TOLERANCE = 0.01
THRESHOLD = 0.05


def _data(n: int) -> tuple[np.ndarray, ...]:
    """Reproduce the direct and memory specifications and the same two events."""
    bank, prior = _bank()
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(bank), size=n, p=prior)
    truth = bank[:, :2].astype(bool)
    # Preserve the original third draw but keep saturation out of the claims.
    flips = rng.random((n, 3))[:, :2] >= RELIABILITY
    asserted = truth[ids] ^ flips
    matches = asserted[:, None, :] == truth
    log_prior = log_softmax(
        np.log(prior) + np.log(np.where(matches, RELIABILITY, 1 - RELIABILITY)).sum(2),
        axis=1,
    )
    chol = np.linalg.cholesky(SIGMA**2 * np.exp(-abs(TIME[:, None] - TIME) / LENGTH))
    noise = np.hstack(
        [_whiten(rng.standard_normal((n, len(TIME))) @ chol.T) for _ in DESIGNS["AB"]]
    )
    means = np.hstack([_whiten(_means(bank, h)) for h in DESIGNS["AB"]])
    return means, means[ids] + noise, log_prior, matches.all(2), ~flips.any(1), ids


def _bounds(
    means: np.ndarray, y: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Bound full likelihoods with k coordinates and a common residual offset.

    Let V have the retained right singular vectors as rows, z=Vy, a=Vmu
    and r=mu-V.T a. Adding (||y||²-||z||²)/2 to each log likelihood gives
    -||z-a||²/2 + y.T r + (||a||²-||mu||²)/2. Bound the last two terms
    uniformly via Cauchy-Schwarz, including numerically discarded components.
    """
    _, s, vt = np.linalg.svd(means, full_matrices=False)
    rank = int((s > s[0] * max(means.shape) * np.finfo(float).eps).sum())
    if not 0 <= k <= rank:
        raise ValueError("Prefix exceeds the available subspace")
    v = vt[:rank]
    a, z = means @ v.T, y @ v.T
    residual = float(np.linalg.norm(means - a @ v, axis=1).max())
    shift = (np.sum(y * y, axis=1) - np.sum(z * z, axis=1)) / 2
    shift -= np.linalg.norm(y, axis=1) * residual
    shift -= (np.sum(a * a, axis=1) - np.sum(means * means, axis=1)).max() / 2
    # Round outwards for the finite precision dot products in this control.
    shift -= (
        64
        * np.finfo(float).eps
        * means.shape[1]
        * (1 + np.sum(y**2, axis=1) + np.sum(means**2, axis=1).max())
    )
    upper = -0.5 * cdist(z[:, :k], a[:, :k], "sqeuclidean")
    return upper, shift, rank, residual


def _flags(
    p: np.ndarray, upper: np.ndarray, correct: np.ndarray, limit: float = THRESHOLD
) -> dict:
    """Compare full posterior risk with observed errors on the issued challenges."""
    issued = upper <= limit
    count = int(issued.sum())
    false = int(correct[issued].sum())
    return {
        "issued": count,
        "false_flags": false,
        "true_flags": count - false,
        "mean_posterior_risk": float(p[issued].mean()) if count else None,
        "mean_risk_bound": float(upper[issued].mean()) if count else None,
        "empirical_risk": false / count if count else None,
    }


def _scan(
    means: np.ndarray, y: np.ndarray, log_prior: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Use full-dimensional residuals only on the indices requested by the scan."""
    upper, shift, rank, residual = _bounds(means, y, k)
    counts, bounds = np.empty(len(y), int), np.empty(len(y))
    weights = np.empty_like(log_prior)
    for i, data in enumerate(y):

        def exact(j: int, obs=data, offset=shift[i]) -> float:
            delta = obs - means[j]
            return float(offset - 0.5 * (delta @ delta))

        result = bounded_scan(log_prior[i], upper[i], exact, TOLERANCE)
        counts[i] = len(result["indices"])
        weights[i] = result["weights"]
        bounds[i] = result["error_bound"]
    return weights, counts, bounds, rank, residual


def simulate(n: int = 6000) -> dict:
    """Audit the probability certificate with exhaustive scoring, outside the scan."""
    if type(n) is not int or n < 1:
        raise ValueError("Need a positive number of systems")
    means, y, log_prior, matches, correct, ids = _data(n)
    log_like = -0.5 * cdist(y, means, "sqeuclidean")
    full = np.exp(log_softmax(log_prior + log_like, axis=1))
    p = np.sum(full * matches, axis=1)
    guards = {}
    for name, weights in [("specified", log_prior), ("uniform", -np.log(len(means)))]:
        q = logsumexp(log_like + weights, axis=1)
        keep = retain_cells(q, log_like, THRESHOLD)
        review = ~(keep & matches).any(axis=1)
        guards[name] = {
            "true_row_lost": int((~keep[np.arange(n), ids]).sum()),
            "true_flags": int((review & ~correct).sum()),
            "false_flags": int((review & correct).sum()),
            "combined_true": int((review & (p <= THRESHOLD) & ~correct).sum()),
            "combined_false": int((review & (p <= THRESHOLD) & correct).sum()),
        }
    scans = {}
    for k in range(3):
        q, counts, bounds, rank, residual = _scan(means, y, log_prior, k)
        tv = 0.5 * np.sum(np.abs(full - q), axis=1)
        estimate = np.sum(q * matches, axis=1)
        error = np.abs(p - estimate)
        if (
            not np.isfinite([tv, error, bounds]).all()
            or np.any(bounds > TOLERANCE + 1e-12)
            or np.any(tv > bounds + 1e-12)
            or np.any(error > tv + 1e-12)
        ):
            raise ValueError("Posterior search certificate failed exhaustive replay")
        scans[str(k)] = {
            "mean_evaluated": float(counts.mean()),
            "median_evaluated": float(np.median(counts)),
            "mean_fraction": float(counts.mean() / len(means)),
            "max_error_bound": float(bounds.max()),
            "max_tv": float(tv.max()),
            "max_claim_error": float(error.max()),
            "certified": _flags(p, np.minimum(1, estimate + bounds), correct),
        }
    # Request only a verdict. Audit independently at several risk tolerances.
    cap, offset, _, _ = _bounds(means, y, 2)
    decisions = []
    for risk in (0.01, 0.05, 0.10):
        visited = []
        ties = 0
        for i, obs in enumerate(y):

            def exact(j, data=obs, c=offset[i]):
                delta = data - means[j]
                return float(c - 0.5 * (delta @ delta))

            r = decision_scan(matches[i], log_prior[i], cap[i], exact, risk)
            visited.append(r["count"])
            if r["challenge"] is None:
                ties += 1
            elif r["challenge"] != bool(p[i] <= risk):
                raise ValueError("Decision differs from full scoring")
        decisions.append(
            {
                "risk": risk,
                "mean_evaluated": float(np.mean(visited)),
                "ties": ties,
                "exhaustive": _flags(p, p, correct, risk),
            }
        )
    return {
        "decisions": decisions,
        "guards": guards,
        "n": n,
        "seed": SEED,
        "heights": DESIGNS["AB"],
        "models": len(means),
        "dimension": means.shape[1],
        "rank": rank,
        "max_residual_norm": residual,
        "tolerance": TOLERANCE,
        "threshold": THRESHOLD,
        "correct": int(correct.sum()),
        "wrong": int((~correct).sum()),
        "full": _flags(p, p, correct),
        "scans": scans,
    }
