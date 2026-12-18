"""Calibration control with an input-driven memory and a fallible scientific claim.

Each draw has two independent training events conditional on the shared gain g.
The measured response is y_e = b_e + g x_e + noise, where x' = u_e - x,
x(0) = 0. Evidence concerns the projected observations after removing each
unknown offset b_e. The two gain hypotheses and noise model are prespecified.
"""

import numpy as np
from scipy.special import expit, logsumexp

from scripts.specification_contrast import log_bf, whiten


def _statistics(
    time: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float, length: float
) -> tuple[np.ndarray, float]:
    """Obtain all draws' scores for one event, allowing an arbitrary intercept."""
    design = np.column_stack((x, np.ones_like(x)))
    effect, constant = whiten(time, design, sigma, length).T
    adjusted = effect - constant * ((constant @ effect) / (constant @ constant))
    return adjusted @ whiten(time, y, sigma, length), float(adjusted @ adjusted)


def _evidence(
    a: tuple[np.ndarray, float], b: tuple[np.ndarray, float]
) -> dict[str, np.ndarray]:
    """Update the N(0,1) gain prior on A before predicting B under H1."""
    sa, ia = a
    sb, ib = b
    variance = 1 / (1 + ia)
    return {
        "A": log_bf(sa, ia, mean=0, sd=1),
        "B_given_A": log_bf(sb, ib, mean=sa * variance, sd=np.sqrt(variance)),
        "AB": log_bf(sa + sb, ia + ib, mean=0, sd=1),
    }


def _metrics(truth: np.ndarray, odds_log: np.ndarray) -> dict:
    """Use proper probability scores and report nonempty reliability bins."""
    p = expit(odds_log)
    bins = np.minimum((10 * p).astype(int), 9)
    calibration = []
    for k in range(10):
        mask = bins == k
        if mask.any():
            calibration.append(
                {
                    "lower": k / 10,
                    "upper": (k + 1) / 10,
                    "n": int(mask.sum()),
                    "predicted": float(p[mask].mean()),
                    "observed": float(truth[mask].mean()),
                }
            )
    return {
        "brier": float(np.mean((p - truth) ** 2)),
        "log_loss": float(np.mean(np.logaddexp(0, (1 - 2 * truth) * odds_log))),
        "calibration": calibration,
    }


def simulate(seed: int = 4201, draws: int = 20_000) -> dict:
    """Compare exact updates with an iid analysis of the same correlated data."""
    if draws < 1:
        raise ValueError("Expected a positive number of draws")
    rng = np.random.default_rng(seed)
    truth = rng.random(draws) < 0.5
    gain = truth * rng.standard_normal(draws)
    claim = truth ^ (rng.random(draws) < 0.2)
    claim_log = np.where(claim, np.log(4), -np.log(4))

    time = np.linspace(0, 8, 65)
    sigma, length = 0.5, 1.0
    pulses = {"A": [1, 3], "B": [2, 6]}
    distance = np.abs(time[:, None] - time[None, :])
    chol = np.linalg.cholesky(sigma**2 * np.exp(-distance / length))
    correlated, iid = {}, {}
    for event, (on, off) in pulses.items():
        # Exact solution for a unit pulse on [on, off).
        x = np.exp(-np.maximum(time - off, 0)) - np.exp(-np.maximum(time - on, 0))
        offset = rng.standard_normal(draws)
        noise = chol @ rng.standard_normal((len(time), draws))
        y = offset + x[:, None] * gain + noise
        correlated[event] = _statistics(time, x, y, sigma, length)
        iid[event] = _statistics(time, x, y, sigma, 0)

    bf = _evidence(correlated["A"], correlated["B"])
    wrong = _evidence(iid["A"], iid["B"])
    sequential = bf["A"] + bf["B_given_A"]
    predictions = {
        "claim_only": claim_log,
        "claim_A": claim_log + bf["A"],
        "claim_AB": claim_log + sequential,
        "AB": bf["AB"],
        "claim_AB_iid": claim_log + wrong["AB"],
    }
    threshold = 20.0
    null = ~truth
    support = {"threshold": threshold, "n": int(null.sum())}
    for name in ("AB", "B_given_A"):
        for suffix, values in (("", bf), ("_iid", wrong)):
            exceeds = values[name][null] >= np.log(threshold)
            support[name + suffix] = float(exceeds.mean()) if exceeds.size else None

    return {
        "seed": seed,
        "draws": draws,
        "design": {
            "sigma": sigma,
            "length": length,
            "samples_per_event": len(time),
            "duration": float(time[-1]),
            "gain_prior_sd": 1.0,
            "class_prior": 0.5,
            "sensitivity": 0.8,
            "specificity": 0.8,
            "decay": 1.0,
            "events": list(pulses),
            "unit_pulses": pulses,
        },
        "information": {k: v[1] for k, v in correlated.items()},
        "max_log_bf_error": float(np.max(np.abs(sequential - bf["AB"]))),
        "metrics": {k: _metrics(truth, v) for k, v in predictions.items()},
        "null_support": support,
    }


def _bank_stats(
    t: np.ndarray,
    response: np.ndarray,
    observations: np.ndarray,
    common: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One score and information per ODE under the same competing explanations."""
    free = whiten(t, common, 0.5, 1)
    q, _ = np.linalg.qr(free)
    x = whiten(t, response, 0.5, 1)
    x -= q @ (q.T @ x)
    y = whiten(t, observations, 0.5, 1)
    return x.T @ y, np.sum(x**2, axis=0)[:, None]


def mixture(a: tuple, b: tuple) -> dict:
    """Integrate a shared model index once, updating weights on event A."""
    rates = len(a[0])
    bf = _evidence(a, b)
    weights = bf["A"] - logsumexp(bf["A"], axis=0)
    return {
        "A": logsumexp(bf["A"], axis=0) - np.log(rates),
        "B_given_A": logsumexp(weights + bf["B_given_A"], axis=0),
        "AB": logsumexp(bf["AB"], axis=0) - np.log(rates),
        "max_AB": np.max(bf["AB"], axis=0),
    }


def rate_panel(seed: int = 4202, draws: int = 6000) -> dict:
    """Test an unknown decay rate and the omission of an immediate input effect."""
    if draws < 2:
        raise ValueError("Need both response classes")
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8, 65)
    rates = np.geomspace(0.125, 8, 24)
    truth = rng.random(draws) < 0.5
    if truth.all() or not truth.any():
        raise ValueError("Need both response classes")
    index = rng.integers(len(rates), size=draws)
    gain = truth * rng.standard_normal(draws)
    claim = truth ^ (rng.random(draws) < 0.2)
    claim_log = np.where(claim, np.log(4), -np.log(4))
    # This direct path exists under both hypotheses. Its effect on the
    # projected observations is exactly zero when allowed as a competitor.
    direct = 2 * rng.standard_normal(draws)
    chol = np.linalg.cholesky(0.25 * np.exp(-abs(t[:, None] - t)))
    rich, narrow = [], []
    for on, off in [(1, 3), (2, 6)]:
        u = ((t >= on) & (t < off)).astype(float)
        x = np.exp(-np.outer(np.maximum(t - off, 0), rates))
        x -= np.exp(-np.outer(np.maximum(t - on, 0), rates))
        y = chol @ rng.standard_normal((len(t), draws))
        y += rng.standard_normal(draws) + x[:, index] * gain + np.outer(u, direct)
        constant = np.ones((len(t), 1))
        rich.append(_bank_stats(t, x, y, np.column_stack([constant, u])))
        narrow.append(_bank_stats(t, x, y, constant))

    good, miss = mixture(*rich), mixture(*narrow)
    error = good["A"] + good["B_given_A"] - good["AB"]
    results = {
        "both_paths": good["AB"],
        "strongest_only": good["max_AB"],
        "missing_direct": miss["AB"],
    }
    return {
        "draws": draws,
        "seed": seed,
        "rates": rates.tolist(),
        "max_log_bf_error": float(np.max(abs(error))),
        "null_draws": int((~truth).sum()),
        "metrics": {
            k: _metrics(truth, claim_log + value)
            | {"false_support": float(np.mean(value[~truth] >= np.log(20)))}
            for k, value in results.items()
        },
    }
