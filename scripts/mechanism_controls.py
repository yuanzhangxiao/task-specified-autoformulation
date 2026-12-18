"""Exact joint controls for fallible statements about a hidden response.

For a square pulse u, x' = k(f(u) - x), x(0) = 0, y = d*u + g*x + noise.
The direct and memory terms can independently be absent. When memory is
present, f(u) is either u or 2*u/(1+u). Both functions agree on {0,1}.
"""

from itertools import product

import numpy as np
from scipy.stats import chi2

from scripts.mechanism_evidence import log_posterior, probabilities, separating_basis
from scripts.specification_contrast import whiten

CLAIMS = ("direct", "memory", "saturating")
TIME = np.linspace(0, 8, 65)
SIGMA, LENGTH, RELIABILITY = 0.35, 0.5, 0.8


def _bank() -> tuple[np.ndarray, np.ndarray]:
    """Enumerate d, g, k, saturation. Absent terms have no free parameters."""
    gains = (0.5, 1.0)
    memory = [(0, 0, False), *product(gains, (0.5, 1.5), (False, True))]
    bank = np.array([(d, *m) for d, m in product((0, *gains), memory)])
    # Half the mass for each switch, then uniform conditional on activation.
    prior = np.where(bank[:, 0] == 0, 0.5, 0.25)
    prior *= np.where(bank[:, 1] == 0, 0.5, 0.5 / (len(memory) - 1))
    return bank, prior


def _means(bank: np.ndarray, amplitude: float) -> np.ndarray:
    """Solve all ODEs analytically over a pulse on [1, 4)."""
    d, g, k, sat = bank.T[:, :, None]
    drive = np.where(sat, 2 * amplitude / (1 + amplitude), amplitude)
    start, end = np.maximum(TIME - 1, 0), np.maximum(TIME - 4, 0)
    x = drive * (np.exp(-k * end) - np.exp(-k * start))
    return d * amplitude * ((TIME >= 1) & (TIME < 4)) + g * x


def _log_likelihood(
    means: np.ndarray, actual: np.ndarray, eps: np.ndarray
) -> np.ndarray:
    """Omit only the common Gaussian constant, retaining the residual norm."""
    mu = whiten(TIME, means.T, SIGMA, LENGTH).T
    y = whiten(TIME, (means[actual] + eps).T, SIGMA, LENGTH).T
    return y @ mu.T - 0.5 * ((mu**2).sum(axis=1) + (y**2).sum(axis=1)[:, None])


def _claims(
    weights: np.ndarray, truth: np.ndarray, statements: np.ndarray, matches: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Score each received statement and their conjunction under one posterior."""
    p = probabilities(weights, truth)
    individual = np.where(statements, p, 1 - p)
    joint = np.clip(np.sum(np.exp(weights) * matches, axis=1), 0, 1)
    return individual, joint


def _breakdown(p: np.ndarray, correct: np.ndarray) -> dict:
    """Group confidence by statement correctness, including empty groups."""
    out = {}
    for label, values in (("correct", p[correct]), ("wrong", p[~correct])):
        out[label] = {
            "n": int(values.size),
            **{
                name: float(x.mean()) if values.size else None
                for name, x in {
                    "mean": values,
                    "below_half": values < 0.5,
                    "at_most_tenth": values <= 0.1,
                    "at_least_nine_tenths": values >= 0.9,
                }.items()
            },
        }
    return out


def _missing(
    log_mass: np.ndarray, b: np.ndarray, sat: np.ndarray, ids: np.ndarray
) -> dict:
    """Remove saturation, then check whether even the best B mean is implausible."""
    # Under any in-bank true mean, min residual <= its chi-square residual.
    # This check depends on the known noise covariance and finite support.
    alpha = 0.05
    cutoff = chi2.isf(alpha, TIME.size)
    wrong = sat[ids]
    reduced = log_mass[wrong][:, ~sat]
    flags = -2 * b[wrong][:, ~sat].max(axis=1) > cutoff
    confident = log_posterior(reduced).max(axis=1) >= np.log(0.9)
    return {
        "alpha": alpha,
        "in_bank_flagged": float(np.mean(-2 * b.max(axis=1) > cutoff)),
        "omitted_draws": int(wrong.sum()),
        "omitted_flagged": float(flags.mean()) if wrong.any() else None,
        "omitted_overconfident": float(confident.mean()) if wrong.any() else None,
        "omitted_confident_unflagged": (
            float((confident & ~flags).mean()) if wrong.any() else None
        ),
    }


def _challenge(events, noise, ids, sat, a, b):
    """Compare generic lack of fit with a fixed rival-informed contrast."""
    means = np.hstack([whiten(TIME, mu.T, SIGMA, LENGTH).T for mu in events])
    y = means[ids] + np.hstack([whiten(TIME, e.T, SIGMA, LENGTH).T for e in noise])
    anchor, basis = separating_basis(means[~sat], means[sat])
    rank = basis.shape[1]
    null = ~sat[ids]
    checks = {
        "last_event": -2 * b[:, ~sat].max(axis=1) > chi2.isf(0.05, TIME.size),
        "both_events": -2 * (a + b)[:, ~sat].max(axis=1)
        > chi2.isf(0.05, means.shape[1]),
        "directional": np.sum(((y - anchor) @ basis) ** 2, axis=1)
        > chi2.isf(0.05, rank),
    }
    return {
        "rank": rank,
        "null": int(null.sum()),
        "alternative": int((~null).sum()),
        "flags": {
            k: {"false": int(v[null].sum()), "true": int(v[~null].sum())}
            for k, v in checks.items()
        },
    }


def simulate(seed: int = 4203, draws: int = 6000) -> dict:
    """Draw systems, issue one fallible assertion per claim and update twice."""
    if draws < 1:
        raise ValueError("Need positive draws")
    rng = np.random.default_rng(seed)
    bank, prior = _bank()
    ids = rng.choice(len(bank), size=draws, p=prior)
    truth = bank[:, [0, 1, 3]].astype(bool)
    statements = truth[ids] ^ (rng.random((draws, 3)) >= RELIABILITY)
    correct = statements == truth[ids]
    agree = statements[:, None, :] == truth
    log_claims = np.log(np.where(agree, RELIABILITY, 1 - RELIABILITY)).sum(axis=2)
    covariance = SIGMA**2 * np.exp(-np.abs(TIME[:, None] - TIME) / LENGTH)
    chol = np.linalg.cholesky(covariance)
    event_a, event_b = _means(bank, 1), _means(bank, 3)
    events = (event_a, event_b)
    noise = [rng.standard_normal((draws, TIME.size)) @ chol.T for _ in events]
    a, b = (_log_likelihood(mu, ids, e) for mu, e in zip(events, noise, strict=True))
    start = np.log(prior) + log_claims
    after_a = log_posterior(start + a)
    combined = log_posterior(after_a + b)
    posterior = {
        "statements": log_posterior(start),
        "data": log_posterior(np.log(prior) + a + b),
        "after_a": after_a,
        "combined": combined,
    }
    scores = {}
    matches = agree.all(axis=2)
    all_correct = correct.all(axis=1)
    consistent = matches.any(axis=1)
    for label, weights in posterior.items():
        p, joint = _claims(weights, truth, statements, matches)
        scores[label] = {
            "brier": float(np.mean((p - correct) ** 2)),
            "joint_brier": float(np.mean((joint - all_correct) ** 2)),
            "product_brier": float(np.mean((p.prod(axis=1) - all_correct) ** 2)),
        }
    p, joint = _claims(combined, truth, statements, matches)
    left = np.flatnonzero(truth[:, 1] & ~truth[:, 2])
    right = np.flatnonzero(truth[:, 2])
    change = (after_a[:, left] - after_a[:, right]) - (start[:, left] - start[:, right])
    return {
        "seed": seed,
        "draws": draws,
        "models": len(bank),
        "design": {
            "gains": [0.5, 1.0],
            "rates": [0.5, 1.5],
            "amplitudes": [1, 3],
            "pulse": [1, 4],
            "sigma": SIGMA,
            "length": LENGTH,
            "reliability": RELIABILITY,
            "samples_per_event": TIME.size,
        },
        "scores": scores,
        "assertions": {
            **{k: _breakdown(p[:, i], correct[:, i]) for i, k in enumerate(CLAIMS)},
            "all": _breakdown(joint, all_correct),
            "consistent": _breakdown(joint[consistent], all_correct[consistent]),
            "pooled": _breakdown(p, correct),
        },
        "ambiguity": {
            "pairs": len(left),
            "max_a_gap": float(np.max(abs(event_a[left] - event_a[right]))),
            "min_b_gap": float(
                np.min(np.max(abs(event_b[left] - event_b[right]), axis=1))
            ),
            "max_a_log_odds_change": float(np.max(abs(change))),
        },
        "challenge": _challenge(events, noise, ids, truth[:, 2], a, b),
        "missing": _missing(start + a + b, b, truth[:, 2], ids),
        "max_sequential_error": float(
            np.max(abs(combined - log_posterior(start + a + b)))
        ),
    }
