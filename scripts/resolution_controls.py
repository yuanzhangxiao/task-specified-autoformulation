"""Known mechanism labels under several observation maps and evidence resolutions."""

from dataclasses import asdict

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from scripts import discrepancy_calibration as dc
from scripts import discrepancy_controls as controls
from scripts import mechanism_controls as mc
from scripts.mechanism_evidence import log_posterior
from scripts.response_resolution import window_matrix

BINS = 8
LAG_FRACTION = 0.025
SCENARIOS = ("matched", "delayed", "smoothed", "confounded")


def _readouts(time: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Map deterministic output to three recording processes, before discrepancy.

    Each signal includes its initial value. The low-pass filter holds the
    previous unfiltered sample over each interval. Output excludes time zero.
    """
    if (
        time.ndim != 1
        or len(time) < 2
        or values.shape[-1] != len(time)
        or not np.isfinite(time).all()
        or not np.isfinite(values).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Require aligned finite observations at increasing times")
    tau = (time[-1] - time[0]) * LAG_FRACTION
    smoothed = values.astype(float, copy=True)
    for j, decay in enumerate(np.exp(-np.diff(time) / tau), start=1):
        smoothed[..., j] = (
            decay * smoothed[..., j - 1] + (1 - decay) * values[..., j - 1]
        )
    return np.stack((values[..., 1:], values[..., :-1], smoothed[..., 1:]))


def _projections(time: np.ndarray, events: int) -> dict[str, np.ndarray]:
    """Use the same nested linear summaries for every candidate and draw."""
    means = np.kron(np.eye(events), window_matrix(time, 1))
    return {
        "level": means.mean(axis=0, keepdims=True),
        "means": means,
        "windows": np.kron(np.eye(events), window_matrix(time, BINS)),
        "full": np.eye(events * (len(time) - 1)),
    }


def _terms(projection: np.ndarray, covs: np.ndarray, means: np.ndarray) -> list:
    """Precompute whitening and normalizers for each common discrepancy law.

    means has axes readout, system, event, time. covs holds the per-event
    covariances. Conditional on a law, errors in distinct events are independent.
    """
    _, _, events, _ = means.shape
    terms = []
    for cov in covs:
        reduced = projection @ np.kron(np.eye(events), cov) @ projection.T
        factor = np.linalg.cholesky(reduced)
        transform = solve_triangular(factor, projection, lower=True).T
        mu = means.reshape(-1, len(transform)) @ transform
        constant = (
            -0.5 * len(factor) * np.log(2 * np.pi) - np.log(factor.diagonal()).sum()
        )
        terms.append((transform, mu, constant - 0.5 * np.square(mu).sum(axis=-1)))
    return terms


def _marginal(terms: list, observations: np.ndarray, models: int) -> np.ndarray:
    """Uniform mixture over discrepancy laws. Retain readout and model axes."""
    y = observations.reshape(-1, observations.shape[-1] * observations.shape[-2])
    joint = -np.inf
    for transform, mu, constant in terms:
        z = y @ transform
        density = z @ mu.T + constant - 0.5 * np.square(z).sum(axis=-1, keepdims=True)
        joint = np.logaddexp(joint, density)
    return (joint - np.log(len(terms))).reshape(*observations.shape[:-2], -1, models)


def _guard(windows: np.ndarray, full: np.ndarray, correct: np.ndarray) -> dict:
    """Keep only confident agreements. Score full posterior on this subset."""
    threshold = controls.THRESHOLD
    keep = ((windows >= threshold) & (full >= threshold)) | (
        (1 - windows >= threshold) & (1 - full >= threshold)
    )
    result = controls._reliability(np.where(keep, full, 0.5), correct)
    return result | {"coverage": result["count"] / correct.size}


def _summary(probabilities: dict, correct: np.ndarray) -> dict:
    """Positive paired improvement denotes lower Brier than full trajectories."""
    scores = {}
    full = probabilities["full"][:, :-1]
    for name, p in probabilities.items():
        result = controls._score(p, correct)
        for row in (result["confident"], result["endorsed"]):
            row["coverage"] = row["count"] / correct.size
        for row in result["by_claim"].values():
            row["coverage"] = row["count"] / len(correct)
        gain = ((full - correct) ** 2 - (p[:, :-1] - correct) ** 2).mean(axis=1)
        scores[name] = result | {
            "improvement": float(gain.mean()),
            "improvement_se": float(gain.std(ddof=1) / np.sqrt(len(gain)))
            if len(gain) > 1
            else None,
        }
    guard = _guard(probabilities["windows"][:, :-1], full, correct)
    return {"scores": scores, "guard": guard}


def simulate(seed: int, draws: int) -> dict:
    """Draw one system, statement set and pair of discrepancy paths per trial.

    The same trials are scored under all scenarios. Truth always refers to
    mechanisms before recording. The extended likelihood puts equal prior
    weight on three recording maps, shared across events. The first three
    scenarios therefore have a supported mean by construction.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("Need a positive integer draw count")
    rng = np.random.default_rng(seed)
    bank, prior = mc._bank()
    truth = bank[:, [0, 1, 3]].astype(bool)
    means = _readouts(
        mc.TIME, np.stack([mc._means(bank, x) for x in controls.AMPLITUDES], axis=1)
    )
    scenarios = np.concatenate((means, means[:1, controls._rivals(bank)]))
    covs = np.array([dc.covariance(mc.TIME, law, 0.0) for law in controls.LAWS])
    factors = np.linalg.cholesky(covs)
    terms = {
        name: _terms(a, covs, means if name == "full" else means[:1])
        for name, a in _projections(mc.TIME, means.shape[2]).items()
    }
    results = {name: [] for name in (*terms, "extended")}
    outcomes = []
    for start in range(0, draws, 512):
        n = min(512, draws - start)
        ids = rng.choice(len(prior), size=n, p=prior)
        laws = rng.integers(len(covs), size=n)
        correct = rng.random((n, len(mc.CLAIMS))) < mc.RELIABILITY
        outcomes.append(correct)
        statements = truth[ids] ^ ~correct
        agree = statements[:, None, :] == truth
        prior_log = np.log(prior) + np.log(
            np.where(agree, mc.RELIABILITY, 1 - mc.RELIABILITY)
        ).sum(axis=-1)
        z = rng.standard_normal((n, means.shape[-1], means.shape[-2]))
        discrepancy = (factors[laws] @ z).transpose(0, 2, 1)
        readings = scenarios[:, ids] + discrepancy
        for name, terms_for_stage in terms.items():
            ll = _marginal(terms_for_stage, readings, len(bank))
            stages = {name: ll[:, :, 0]}
            if name == "full":
                stages["extended"] = logsumexp(ll, axis=2) - np.log(len(means))
            for key, likelihood in stages.items():
                weights = log_posterior(prior_log + likelihood)
                outcomes_by_scenario = []
                for w in weights:
                    p, joint = mc._claims(w, truth, statements, agree.all(axis=2))
                    outcomes_by_scenario.append(np.column_stack((p, joint)))
                results[key].append(np.stack(outcomes_by_scenario))
    joined = {key: np.concatenate(batches, axis=1) for key, batches in results.items()}
    actual = np.concatenate(outcomes)
    return {
        "seed": seed,
        "draws": draws,
        "models": len(bank),
        "design": {
            "amplitudes": list(controls.AMPLITUDES),
            "claims": list(mc.CLAIMS),
            "reliability": mc.RELIABILITY,
            "confidence": controls.THRESHOLD,
            "samples_per_event": len(mc.TIME) - 1,
            "windows": BINS,
            "noise_sd": 0.0,
            "laws": [asdict(law) for law in controls.LAWS],
            "law_prior": "uniform, shared across events",
            "extended_readouts": list(SCENARIOS[:3]),
            "readout_prior": "uniform, shared across events",
            "lag_fraction": LAG_FRACTION,
            "guard_probabilities": "full posterior restricted to confident agreements",
        },
        "scenarios": {
            k: _summary({name: v[j] for name, v in joined.items()}, actual)
            for j, k in enumerate(SCENARIOS)
        },
    }
