"""Illustrate a noisy measured start, without assuming any benchmark is noisy.

A Gaussian likelihood for an affine map of a conditional initial state. The
controlled rate check has a different interpretation, a frequentist pivot for
a fixed but unknown true start, averaged over all measurement errors.
"""

from __future__ import annotations

import argparse
import json
from math import isfinite, log, pi
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks


def initial_update(
    prior_mean: float, prior_sd: float, reading: float, sensor_sd: float
) -> tuple[float, float]:
    """Condition one state on one independent observation with known SD."""
    if (
        not all(map(isfinite, (prior_mean, prior_sd, reading, sensor_sd)))
        or min(prior_sd, sensor_sd) < 0
    ):
        raise ValueError("Invalid initial distribution")
    if prior_sd == 0:
        if sensor_sd == 0 and reading != prior_mean:
            raise ValueError("Conflicting exact information")
        return prior_mean, 0.0
    if sensor_sd == 0:
        return reading, 0.0
    denom = np.hypot(prior_sd, sensor_sd)
    weight = (prior_sd / denom) ** 2
    return (
        float((1 - weight) * prior_mean + weight * reading),
        float((prior_sd / denom) * sensor_sd),
    )


def log_score(residual, measurement_sd, initial_effect) -> float:
    """Log density for independent measurements plus a shared initial uncertainty.

    residual is centered at the conditional predictive mean. Each column of
    initial_effect maps an independent standard normal into the predicted
    samples. For independent event starts stack these as separate blocks.
    """
    r, sd, b = [
        np.asarray(x, float) for x in (residual, measurement_sd, initial_effect)
    ]
    if (
        r.ndim != 1
        or not r.size
        or sd.shape != r.shape
        or b.ndim != 2
        or b.shape[0] != r.size
        or np.any(sd <= 0)
        or not all(np.isfinite(x).all() for x in (r, sd, b))
    ):
        raise ValueError("Expected aligned finite arrays and positive measurement SDs")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        z = r / sd
        q, s, _ = np.linalg.svd(b / sd[:, None], full_matrices=False)
        a = q.T @ z
        perp = z - q @ a
        var = 1 + s * s
        quadratic = perp @ perp + np.sum(a * a / var)
        logdet = 2 * np.log(sd).sum() + np.log(var).sum()
        return float(-0.5 * (len(z) * log(2 * pi) + logdet + quadratic))


def check(
    decay: float, n: int, ratio: float, alpha: float, trials: int, seed: int
) -> dict:
    """Two-sided test of zero average residual, at n unit-spaced observations."""
    if (
        not 0 <= decay <= 100
        or not 0 <= ratio <= 100
        or not 0 < alpha < 1
        or not 1 <= n <= 10000
        or not 1 <= trials <= 1_000_000
    ):
        raise ValueError("Invalid control settings")
    gains = np.exp(-decay * np.arange(1, n + 1))
    # For future SD 1, n**(-1/2) sum_i (e_i - gains_i e_0)
    strength = ratio * float(gains.sum()) / np.sqrt(n)
    multiplier = float(np.hypot(1.0, strength))
    threshold = float(-ndtri(alpha / 2))
    if not isfinite(threshold):
        raise ValueError("Unrepresentable tail probability")
    rng = np.random.default_rng(seed)
    # Direct propagation of independently sampled errors, in small batches.
    naive = adjusted = 0
    size = max(1, min(2048, 250000 // n))
    for i in range(0, trials, size):
        draws = rng.standard_normal((min(size, trials - i), n + 1))
        residuals = draws[:, 1:] - ratio * draws[:, :1] * gains
        z = np.sum(residuals, axis=1) / np.sqrt(n)
        naive += int(np.count_nonzero(abs(z) > threshold))
        adjusted += int(np.count_nonzero(abs(z) > threshold * multiplier))
    return {
        "initial_sd_over_future_sd": ratio,
        "standard_error_factor": multiplier,
        "ignore_start_exact": float(2 * ndtr(-threshold / multiplier)),
        "account_for_start_exact": alpha,
        "ignore_start_simulation": naive / trials,
        "account_for_start_simulation": adjusted / trials,
    }


def run(root: Path) -> dict:
    """Reproduce a dimensionless calibration example without opening any data."""
    config = {"decay": 0.05, "n": 20, "alpha": 0.05, "trials": 100_000, "seed": 101}
    ratios = [0.0, 0.25, 0.5, 1.0, 2.0]
    with _lock(root):
        pin = locks.pin(
            root,
            config | {"ratios": ratios},
            {"example": content_hash(Path(__file__).read_text())},
        )
        results = [
            locks.stage(root, f"case-{i}", pin, lambda r=r: check(ratio=r, **config))
            for i, r in enumerate(ratios)
        ]
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "settings": config,
                "controls": results,
                "scope": "controlled affine example, no benchmark measurements",
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(json.dumps(run(cli.parse_args().root), indent=2))
