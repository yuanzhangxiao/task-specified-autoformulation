"""Compare a mechanism with its absence under uncertain initial measurements.

All candidates in a comparison must have the same conditional covariance.
This adapter is for assessment of the named candidates and experiment design.
It does not license new graph-wide exclusions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import start_uncertainty
from scripts.graph_release import bayes, design, locks, projection, risk


def whiten(rows, measurement_sd, effect) -> np.ndarray:
    """Whiten row vectors for covariance diag(sd**2) + effect @ effect.T."""
    x, sd, b = [np.asarray(a, dtype=float) for a in (rows, measurement_sd, effect)]
    if (
        x.ndim != 2
        or not all(x.shape)
        or sd.shape != (x.shape[1],)
        or np.any(sd <= 0)
        or b.ndim != 2
        or b.shape[0] != sd.size
        or not all(np.isfinite(a).all() for a in (x, sd, b))
    ):
        raise ValueError(
            "Expected aligned rows, positive sensor SDs and a common effect matrix"
        )
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        u, s, _ = np.linalg.svd(b / sd[:, None], full_matrices=False)
        z = x / sd
        coords = z @ u
        # Keep the orthogonal component. Shrink only the directions shared
        # with uncertainty propagated from the initial values.
        result = (z - coords @ u.T) + (coords / np.hypot(1, s)) @ u.T
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite whitened observation")
    return result


def roster(means, log_prior, measurement_sd, effect) -> projection.Mixture:
    """Use conditional means and prior weights given the initial observations."""
    m = whiten(means, measurement_sd, effect)
    return projection.Mixture(m, np.asarray(log_prior, float), np.ones(len(m)))


def paired(
    preparation: str,
    *,
    decay: float,
    steps: int,
    delay: int,
    sensor_sd: float,
    prior_sd: float,
    amplitude: float,
    alpha: float,
    bins: int,
) -> dict:
    """Two runs with equal and opposite prescribed pulses after measuring the start."""
    if (
        type(steps) is not int
        or type(delay) is not int
        or not 0 < delay < steps
        or not 0 < alpha < 1
        or not sensor_sd > 0
        or prior_sd < 0
        or decay < 0
        or amplitude <= 0
        or not np.isfinite([sensor_sd, prior_sd, decay, amplitude]).all()
    ):
        raise ValueError("Invalid paired study")
    t = np.arange(1, steps + 1)
    g = np.exp(-decay * t)
    # Condition on zero readings from independent sensors with a centered prior.
    _, s = start_uncertainty.initial_update(0.0, prior_sd, 0.0, sensor_sd)
    if preparation == "common":
        _, s = start_uncertainty.initial_update(0.0, s, 0.0, sensor_sd)
        b = np.r_[g, g][:, None] * s
    elif preparation == "separate":
        b = np.kron(np.eye(2), g[:, None]) * s
    elif preparation == "exact":
        b = np.empty((2 * steps, 0))
        s = 0.0
    else:
        raise ValueError("Declare the preparation")
    sd = np.full(2 * steps, sensor_sd)
    labels = np.array([False, True])
    laws = []
    results = []
    for start in [0, delay]:
        h = np.where(
            t > start, amplitude * np.exp(-decay * np.maximum(t - start, 0)), 0.0
        )
        delta = np.r_[h, -h]
        means = np.array([np.zeros_like(delta), delta])
        model = roster(means, [0.0, 0.0], sd, b)
        laws.append(model)
        item = risk.bounds(model, labels, bins=bins)
        d = item["nearest_sd"]
        # The optimal one-sided test between two prespecified simple hypotheses.
        results.append(
            {
                "pulse_after_reading": start,
                "distance": d,
                "positive_direction_power": float(ndtr(d + ndtri(alpha))),
                "equal_prior_probability_of_error": float(ndtr(-d / 2)),
                "expected_log_bayes_factor_if_present": 0.5 * d**2,
                "brier_bounds": [item["lower_brier"], item["upper_brier"]],
            }
        )
    rule = design.select(
        laws, labels, seed=0, budget=design.Budget(bins=bins, steps=())
    )
    return {
        "preparation": preparation,
        "posterior_start_sd": s,
        "alternatives": results,
        "decision": rule,
    }


def run(root: Path) -> dict:
    """Check two observation schedules without reading benchmark records."""
    settings = {
        "decay": 0.05,
        "steps": 20,
        "delay": 15,
        "sensor_sd": 1.0,
        "prior_sd": 3.0,
        "amplitude": 0.75,
        "alpha": 0.05,
        "bins": 8192,
    }
    modes = ("exact", "common", "separate")
    files = [Path(__file__), Path(start_uncertainty.__file__)]
    with _lock(root):
        key = locks.pin(
            root,
            {**settings, "modes": list(modes)},
            {
                "local": {path.name: content_hash(path.read_text()) for path in files},
                "library": locks.revision(
                    *(
                        m.__name__.split(".")[-1]
                        for m in (bayes, design, projection, risk)
                    )
                ),
            },
        )
        cases = [
            locks.stage(root, name, key, lambda n=name: paired(n, **settings))
            for name in modes
        ]
        return sealed_write(
            root / "summary.json",
            {
                "plan": key,
                "settings": settings,
                "cases": cases,
                "scope": "two fixed affine Gaussian mechanisms, simulated design only",
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    print(json.dumps(run(cli.parse_args().root), indent=2))
