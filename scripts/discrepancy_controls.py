"""Check posterior reliability on a known joint model and a confounded readout."""

from dataclasses import asdict
from itertools import product

import numpy as np
from scipy.special import logsumexp

from scripts import discrepancy_calibration as dc
from scripts import mechanism_controls as mc
from scripts.mechanism_evidence import log_posterior

LAWS = tuple(
    dc.Law(*args) for args in product(("exp", "matern32"), (0.05, 0.2), (0.125, 0.5))
)
NOISE = (0.0, 0.125)
THRESHOLD = 0.95
AMPLITUDES = (1, 3)


def _reliability(
    p: np.ndarray, correct: np.ndarray, *, positive_only: bool = False
) -> dict:
    """Compare claimed error to realized error, clustering by independent draw."""
    confidence = p if positive_only else np.maximum(p, 1 - p)
    keep = confidence >= THRESHOLD
    error = ((p >= 0.5) != correct) & keep
    count = int(keep.sum())
    n = len(p)
    out = {
        "count": count,
        "wrong": int(error.sum()),
        "predicted_error": None,
        "realized_error": None,
        "gap_se": None,
    }
    if count:
        out["realized_error"] = float(error.sum() / count)
        out["predicted_error"] = float(1 - confidence[keep].mean())
        # Ratio SE for sum(observed - predicted errors) / sum(retained).
        gap = out["realized_error"] - out["predicted_error"]
        centered = (error - keep * (1 - confidence + gap)).sum(axis=1)
        if n > 1:
            out["gap_se"] = float(centered.std(ddof=1) * np.sqrt(n) / count)
    return out


def _score(predictions: np.ndarray, correct: np.ndarray) -> dict:
    """Score individual assertion probabilities and their joint probability."""
    p, joint = predictions[:, :-1], predictions[:, -1]
    return {
        "brier": float(np.mean((p - correct) ** 2)),
        "joint_brier": float(np.mean((joint - correct.all(axis=1)) ** 2)),
        "confident": _reliability(p, correct),
        "endorsed": _reliability(p, correct, positive_only=True),
        "by_claim": {
            label: _reliability(p[:, [i]], correct[:, [i]])
            for i, label in enumerate(mc.CLAIMS)
        },
    }


def _rivals(bank: np.ndarray) -> np.ndarray:
    """Index the model mimicked by an unmodeled input-dependent readout bias.

    The direct mechanism d is unchanged. The readout adds (d_rival - d) u
    to each trajectory, so observations cannot separate these two explanations.
    """
    index = {tuple(row): i for i, row in enumerate(bank)}
    return np.array([index[(float(d == 0), g, k, s)] for d, g, k, s in bank])


def _likelihoods(
    means: np.ndarray, observations: np.ndarray, law_ids: np.ndarray, noise_sd: float
) -> dict:
    """Compare a known law, a shared unknown law, and uncorrelated errors.

    means has axes model, event, time. observations has axes bias condition,
    draw, event, time. All arrays omit the exact initial sample.
    """
    variance = np.array([law.sd**2 + noise_sd**2 for law in LAWS])[law_ids]
    joint = np.zeros((*observations.shape[:2], len(means), len(LAWS)))
    rss = np.zeros((len(law_ids), len(means)))
    for event in range(means.shape[1]):
        r = means[:, event] - observations[:, :, None, event]
        joint += dc.log_laws(
            mc.TIME, np.moveaxis(r, -1, 0), noise_sd=noise_sd, laws=LAWS
        )
        rss += np.square(r[0]).sum(axis=-1)
    # One uniform law per draw, shared across both independent events.
    mixture = logsumexp(joint, axis=-1) - np.log(len(LAWS))
    return {
        "oracle": joint[0, np.arange(len(law_ids)), :, law_ids],
        "mixture": mixture[0],
        # The known marginal variance is common to all candidate models.
        "iid": -0.5 * rss / variance[:, None],
        "omitted_effect": mixture[1],
    }


def simulate(seed: int, draws: int) -> dict:
    """Sample models from the original prior, then assertions and two pulses."""
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("Need a positive integer draw count")
    rng = np.random.default_rng(seed)
    bank, prior = mc._bank()
    truth = bank[:, [0, 1, 3]].astype(bool)
    means = np.stack([mc._means(bank, x)[:, 1:] for x in AMPLITUDES], axis=1)
    rivals = _rivals(bank)
    factors = np.linalg.cholesky([dc.covariance(mc.TIME, law, 0.0) for law in LAWS])
    batches = {sd: {} for sd in NOISE}
    outcomes = []
    for start in range(0, draws, 128):
        size = min(draws - start, 128)
        ids = rng.choice(len(bank), size=size, p=prior)
        law_ids = rng.integers(len(LAWS), size=size)
        correct = rng.random((size, len(mc.CLAIMS))) < mc.RELIABILITY
        outcomes.append(correct)
        statements = truth[ids] ^ ~correct
        agree = statements[:, None, :] == truth
        log_prior = np.log(prior) + np.log(
            np.where(agree, mc.RELIABILITY, 1 - mc.RELIABILITY)
        ).sum(axis=-1)
        # Hold the simulated system, assertions and discrepancy fixed across
        # measurement settings. Each event has an independent discrepancy path.
        z = rng.standard_normal((size, means.shape[2], means.shape[1]))
        delta = (factors[law_ids] @ z).transpose(0, 2, 1)
        sensor = rng.standard_normal(delta.shape)
        y = means[np.stack([ids, rivals[ids]])] + delta
        for sd in NOISE:
            ll = _likelihoods(means, y + sd * sensor, law_ids, sd)
            for key, likelihood in {"statements": 0.0, **ll}.items():
                weights = log_posterior(log_prior + likelihood)
                p, joint = mc._claims(weights, truth, statements, agree.all(axis=2))
                batches[sd].setdefault(key, []).append(np.column_stack((p, joint)))
    actual = np.concatenate(outcomes)
    settings = []
    for sd, methods in batches.items():
        scores = {k: _score(np.concatenate(v), actual) for k, v in methods.items()}
        omitted = scores.pop("omitted_effect")
        settings.append({"noise_sd": sd, "scores": scores, "omitted_effect": omitted})
    return {
        "seed": seed,
        "draws": draws,
        "models": len(bank),
        "design": {
            "laws": [asdict(law) for law in LAWS],
            "law_prior": "uniform, shared over events",
            "amplitudes": list(AMPLITUDES),
            "samples_per_event": means.shape[-1],
            "reliability": mc.RELIABILITY,
            "claims": list(mc.CLAIMS),
            "confidence": THRESHOLD,
            "omitted_effect": "add (1[d = 0] - d) u to both recorded responses",
        },
        "settings": settings,
    }
