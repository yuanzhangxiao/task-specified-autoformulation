"""Measurement decisions for one prespecified role. No model selection here."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import bayes, design, testing
from .geometry import Instrument, Panel, Policy, Space, features, rows


@dataclass(frozen=True)
class ReadingMap:
    """Linear instrument link, learned only on a separate calibration sample."""

    intercept: float
    slopes: list[float]
    prediction: np.ndarray
    rms_pilot: float
    rank: int


def calibrate(x: np.ndarray, pilot: np.ndarray, new: np.ndarray) -> ReadingMap:
    """One affine least-squares calibration, with no per-event adjustment."""
    a, b = features(x), features(new)
    y = np.asarray(pilot, float)
    if y.shape != (len(a),) or not np.isfinite(y).all() or a.shape[1] != b.shape[1]:
        raise ValueError("Incompatible pilot and assessment positions")
    # Use centered pilot features, removing exactly flat pilot columns.
    start = a[0, 1:]
    delta = a[:, 1:] - start
    mu = delta.mean(axis=0)
    centered = delta - mu
    y0 = y - y[0]
    yc = y0 - y0.mean()
    scales = np.max(np.abs(centered), axis=0)
    scales[scales == 0] = 1
    slopes, _, rank, singular = np.linalg.lstsq(centered / scales, yc, rcond=None)
    if rank and singular[rank - 1] < 1e-9 * singular[0]:
        raise ArithmeticError("Unstable pilot calibration")
    slopes = slopes / scales
    # Pilot null vectors may not change unseen predictions.
    if (
        Space.affine("pilot", a[:, 1:]).rank != rank + 1
        or Space.affine("both", np.vstack([a, b])[:, 1:]).rank != rank + 1
    ):
        raise ValueError("Pilot does not identify the calibration on this design")
    return ReadingMap(
        float(y[0] + y0.mean() - (start + mu) @ slopes),
        slopes.tolist(),
        y[0] + y0.mean() + (b[:, 1:] - start - mu) @ slopes,
        float(np.linalg.norm(yc - centered @ slopes) / np.sqrt(len(y))),
        int(rank + 1),
    )


def clean(panel: Panel, y: np.ndarray, rule: Policy) -> dict:
    """A deterministic calculation only. Never infer a noise level here."""
    panel.check_scale(y, rule.low)
    d = panel.distances(y)
    if len(d) != 1:
        raise ValueError("One clean mean required")
    best = int(np.argmin(d[0, 1:])) + 1
    gap = float(panel.margins(d, rule)[0])
    status = "within_and_separated"
    if panel.blockage:
        status = panel.blockage
    elif d[0, 0] >= rule.tolerance + rule.bias:
        status = "misses_tolerance"
    elif gap <= 0:
        status = "insufficient_margin"
    return {
        "status": status,
        "rms": dict(zip(panel.labels, d[0].tolist(), strict=True)),
        "nearest_rival": panel.labels[best],
        "margin": gap,
    }


@dataclass(frozen=True)
class Batch:
    """Each index is a different experiment at the same fixed budget."""

    p_values: np.ndarray
    posterior: bayes.Posterior
    passes_test: np.ndarray
    passes_posterior: np.ndarray
    endorse: np.ndarray
    robust_endorse: np.ndarray


def evaluate(
    panel: Panel,
    prior: bayes.Mixture,
    y: np.ndarray,
    sd: float,
    rule: Policy,
) -> Batch:
    d = panel.distances(y)
    p = testing.p_values(panel, d, sd, rule)
    post = bayes.update(panel, prior, y, sd, rule)
    guarded = p.max(axis=1) <= rule.alpha
    adequate = post.probability.lower.min(axis=1) >= rule.threshold
    robust = post.robust.min(axis=1) >= rule.threshold
    return Batch(p, post, guarded, adequate, guarded & adequate, guarded & robust)


def assessment(
    panel: Panel,
    prior: bayes.Mixture,
    values: np.ndarray,
    sd: float,
    rule: Policy,
) -> dict:
    """A single fixed-budget verdict with clause and prior sensitivity details."""
    y = rows(values, panel.n)
    if len(y) != 1:
        raise ValueError("One average per position required")
    if reason := panel.blockage:
        return {"status": "withheld", "reason": reason}
    batch = evaluate(panel, prior, y, sd, rule)
    prior_event = bayes.prior_bounds(panel, prior, rule)
    post = batch.posterior
    p = post.probability
    # Public decision requires the registered contamination protection too.
    status = "measurement_endorsed" if batch.robust_endorse[0] else "unresolved"
    window = testing.tolerance_window(panel, y, sd, rule)
    return {
        "status": status,
        "causal_role": "not_assessed",
        "labels": panel.labels,
        "df": panel.df.tolist(),
        "observed_rms": panel.distances(y)[0].tolist(),
        "p_values": batch.p_values[0].tolist(),
        "joint_p": float(batch.p_values[0].max()),
        "test_window": asdict(window) | {"nonempty": window.nonempty},
        "worst_posterior_lower": float(post.robust.min()),
        "supported_without_contamination": bool(batch.endorse[0]),
        "prior_sensitivity": [
            {
                "weights": w.tolist(),
                "prior_event": [
                    float(prior_event.lower[i]),
                    float(prior_event.upper[i]),
                ],
                "posterior_event": [float(p.lower[0, i]), float(p.upper[0, i])],
                "posterior_clauses": p.components[0, i].tolist(),
                "log_relative_evidence": float(post.log_evidence[0, i]),
                "outside_mass_lower": float(post.robust[0, i]),
                "outside_mass_limit": float(post.mass_limit[0, i]),
            }
            for i, w in enumerate(prior.weights)
        ],
        "log_best_violation": float(post.log_bad[0]),
    }


def prospect(
    panel: Panel,
    prior: bayes.Mixture,
    mean: np.ndarray,
    device: Instrument,
    budgets: list[int],
    rule: Policy,
    power: float,
) -> dict:
    """An optimistic floor, and the first tested sufficient count if available."""
    if reason := panel.blockage:
        return {"status": "withheld", "reason": reason}
    result = clean(panel, mean, rule)
    minimum = design.required_repeats(
        panel.n, result["margin"], device, rule.alpha, power
    )
    plans = [
        design.plan(panel, prior, mean, device, r, rule) for r in sorted(set(budgets))
    ]
    possible = next((p.repeats for p in plans if p.combined_upper >= power), None)
    enough = next((p.repeats for p in plans if p.combined_lower >= power), None)
    return {
        "status": "planned",
        "positions": panel.n,
        "mean": result,
        "necessary_binary": minimum,
        "first_grid_not_excluded": possible,
        "first_grid_sufficient": enough,
        "power_goal": power,
        "budgets": [asdict(p) for p in plans],
    }
