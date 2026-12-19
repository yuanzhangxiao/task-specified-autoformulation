"""Paired controls for an omitted state and an incorrect saturation law.

All systems have y = d*u + g*x. In the cascade, z' = k*(f(u) - z) and
x' = k*(z - x) replace x' = k*(f(u) - x). The Hill alternative changes
only the shape of a saturating drive. The three statements refer to direct
response, active memory, and a saturating memory drive, never its exact order.
"""

from dataclasses import asdict

import numpy as np
from scipy.special import logsumexp

from scripts import discrepancy_calibration as dc
from scripts import discrepancy_controls as controls
from scripts import mechanism_controls as mc
from scripts import resolution_controls as rc
from scripts.mechanism_evidence import log_posterior, probabilities

SHAPES = ("matched", "cascade", "hill", "both")


def _means(bank: np.ndarray) -> np.ndarray:
    """Exact post-initial pulse responses by shape, system, event and time."""
    d, g, k, sat = bank.T[:, :, None, None]
    u = np.asarray(controls.AMPLITUDES, float)[:, None]
    time = mc.TIME[1:]
    direct = d * u * ((time >= 1) & (time < 4))
    start, end = k * np.maximum(time - 1, 0), k * np.maximum(time - 4, 0)
    single = np.exp(-end) - np.exp(-start)
    cascade = (1 + end) * np.exp(-end) - (1 + start) * np.exp(-start)
    drives = [np.where(sat, 2 * u**h / (1 + u**h), u) for h in (1, 2)]
    return np.stack(
        [direct + g * drive * x for drive in drives for x in (single, cascade)]
    )


def _paired(gain: np.ndarray) -> dict:
    """Summarize one loss difference per independent draw."""
    n = len(gain)
    return {
        "mean": float(gain.mean()),
        "se": float(gain.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
    }


def _summary(scores: dict[str, np.ndarray], correct: np.ndarray) -> dict:
    """Average over shapes and claims within each independent paired draw."""
    n = len(correct)
    losses = {
        key: np.square(p - correct[:, None, :]).mean(axis=(1, 2))
        for key, p in scores.items()
    }
    results = {}
    for key, p in scores.items():
        outcomes = np.broadcast_to(correct[:, None, :], p.shape)
        conf = controls._reliability(p.reshape(n, -1), outcomes.reshape(n, -1))
        gain = _paired(losses["narrow_full"] - losses[key])
        results[key] = {
            "brier": float(losses[key].mean()),
            "improvement": gain["mean"],
            "improvement_se": gain["se"],
            "confident": conf | {"coverage": conf["count"] / p.size},
        }
    window_gain = {
        family: _paired(losses[f"{family}_full"] - losses[f"{family}_windows"])
        for family in ("narrow", "expanded")
    }
    return {"draws": n, "scores": results, "window_gain": window_gain}


def run(draws: int, seed: int) -> dict:
    """Compare two evidence resolutions and two families on shared trials.

    The mixture integrates a uniform true shape exactly within each trial.
    It matches the expanded prior. Fixed shapes and changed subsets are
    stress tests, with no conditional calibration guarantee.
    """
    if type(draws) is not int or draws <= 0:
        raise ValueError("Require a positive integer draw count")
    if type(seed) is not int or seed < 0:
        raise ValueError("Require a nonnegative integer seed")
    rng = np.random.default_rng(seed)
    bank, prior = mc._bank()
    truth = bank[:, [0, 1, 3]].astype(bool)
    means = _means(bank)
    covs = np.stack([dc.covariance(mc.TIME, law, 0.0) for law in controls.LAWS])
    factors = np.linalg.cholesky(covs)
    projections = rc._projections(mc.TIME, means.shape[2])
    terms = {
        key: rc._terms(projections[key], covs, means) for key in ("full", "windows")
    }
    ids = rng.choice(len(bank), draws, p=prior)
    laws = rng.integers(len(covs), size=draws)
    correct = rng.random((draws, len(mc.CLAIMS))) < mc.RELIABILITY
    statements = truth[ids] ^ ~correct
    results = {
        f"{family}_{key}": np.empty((draws, len(SHAPES), len(mc.CLAIMS)))
        for family in ("narrow", "expanded")
        for key in terms
    }
    for start in range(0, draws, 512):
        batch = slice(start, start + 512)
        agree = statements[batch, None, :] == truth
        prior_log = np.log(prior) + np.log(
            np.where(agree, mc.RELIABILITY, 1 - mc.RELIABILITY)
        ).sum(axis=-1)
        z = rng.standard_normal((len(prior_log), means.shape[-1], means.shape[-2]))
        discrepancy = (factors[laws[batch]] @ z).transpose(0, 2, 1)
        readings = means[:, ids[batch]] + discrepancy
        for key, stage in terms.items():
            ll = rc._marginal(stage, readings, len(bank))
            # Integrate one shape per system after scoring both events jointly.
            expanded = logsumexp(ll, axis=2) - np.log(len(SHAPES))
            for family, likelihood in (("narrow", ll[:, :, 0]), ("expanded", expanded)):
                p = probabilities(log_posterior(prior_log + likelihood), truth)
                assertions = np.where(statements[batch], p, 1 - p)
                results[f"{family}_{key}"][batch] = assertions.swapaxes(0, 1)

    scenarios = {"mixture": {"all": _summary(results, correct), "changed": None}}
    for j, name in enumerate(SHAPES):
        scores = {k: v[:, j : j + 1] for k, v in results.items()}
        changed = np.any(means[j] != means[0], axis=(1, 2))[ids]
        subset = {k: v[changed] for k, v in scores.items()}
        scenarios[name] = {
            "all": _summary(scores, correct),
            "changed": _summary(subset, correct[changed]) if changed.any() else None,
        }
    return {
        "draws": draws,
        "seed": seed,
        "design": {
            "models": len(bank),
            "amplitudes": list(controls.AMPLITUDES),
            "claims": list(mc.CLAIMS),
            "reliability": mc.RELIABILITY,
            "confidence": controls.THRESHOLD,
            "samples_per_event": means.shape[-1],
            "windows": rc.BINS,
            "noise_sd": 0.0,
            "laws": [asdict(law) for law in controls.LAWS],
            "law_prior": "uniform, shared across events",
            "expanded_shapes": list(SHAPES),
            "shape_prior": "uniform, shared across events",
            "improvement": "narrow_full Brier minus reported Brier",
            "window_gain": "full Brier minus windows Brier for the same family",
            "mixture": "four paired shapes per draw, clustered by draw",
        },
        "scenarios": scenarios,
    }
