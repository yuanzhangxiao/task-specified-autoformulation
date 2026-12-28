"""Registered fixed-budget sampling experiments, independent of the solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv

from . import bayes, decision
from .geometry import Instrument, Panel, Policy


@dataclass(frozen=True)
class Experiment:
    """Known illustrative noise on assessment observations, in pilot SDs."""

    tolerance: float = 0.1
    sensitivity: tuple[float, ...] = (0.03, 0.1, 0.3)
    sd: float = 0.1
    family_error: float = 0.05
    posterior_threshold: float = 0.95
    outside_mass: float = 0.01
    power_goal: float = 0.90
    simulation_error: float = 0.05
    draws: int = 2048
    repeats: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    seed: int = 20261228

    def rule(self, n_claims: int, scale: float) -> Policy:
        return Policy(
            self.tolerance * scale,
            self.family_error / n_claims,
            self.posterior_threshold,
            contamination=self.outside_mass,
        )

    def error(self, n_claims: int) -> float:
        return self.simulation_error / (n_claims * len(self.repeats))


def summarize(x: np.ndarray) -> list[float]:
    """Empirical 5th, median and 95th percentiles."""
    return np.quantile(x, [0.05, 0.50, 0.95]).tolist()


def counts(flags: np.ndarray, error: float) -> dict:
    """One-sided exact lower confidence limit on the simulation probability."""
    k = int(flags.sum())
    n = len(flags)
    if not 0 < error < 1 or flags.ndim != 1 or not n or flags.dtype.kind != "b":
        raise ValueError("Need a binary experiment and one-sided error budget")
    lower = 0.0 if k == 0 else float(betaincinv(k, n - k + 1, error))
    return {"successes": k, "trials": n, "rate": k / n, "lower": lower}


def experiment(
    panel: Panel,
    prior: bayes.Mixture,
    mean: np.ndarray,
    sd: float,
    rule: Policy,
    normal_errors: np.ndarray,
    error: float,
) -> dict:
    """Simulate new sensor errors, holding the pilot and noiseless mean fixed."""
    if mean.shape != (panel.n,) or normal_errors.shape[1:] != (panel.n,):
        raise ValueError("Each trial must cover the entire panel")
    y = mean + sd * normal_errors
    result = decision.evaluate(panel, prior, y, sd, rule)
    p = result.posterior.probability
    guard = result.p_values
    return {
        "sd_of_mean": sd,
        "combined": counts(result.endorse, error),
        "guard": counts(result.passes_test, error),
        "posterior": counts(result.passes_posterior, error),
        "robust": counts(result.robust_endorse, error),
        "failure_counts": {
            "target": int((guard[:, 0] > rule.alpha).sum()),
            "rival": int((guard[:, 1:].max(axis=1) > rule.alpha).sum()),
            "posterior_only_after_test": int(
                (result.passes_test & ~result.passes_posterior).sum()
            ),
        },
        "quantiles": {
            "posterior_lower": summarize(p.lower.min(axis=1)),
            "posterior_upper": summarize(p.upper.max(axis=1)),
            "width_at_middle_vertex": summarize(p.upper[:, 1] - p.lower[:, 1]),
            "outside_lower": summarize(result.posterior.robust.min(axis=1)),
            "tolerable_mass": summarize(result.posterior.mass_limit.min(axis=1)),
        },
        "illustrative_draw": decision.assessment(panel, prior, y[0], sd, rule),
    }


def design_summary(
    panel: Panel,
    prior: bayes.Mixture,
    mean: np.ndarray,
    device: Instrument,
    rule: Policy,
    config: Experiment,
) -> dict:
    """Keep the ordinary criterion separate from robustness to outside mass."""
    baseline = Policy(rule.tolerance, rule.alpha, rule.threshold, rule.bias)
    args = (panel, prior, mean, device, list(config.repeats))
    return {
        "primary": decision.prospect(*args, baseline, config.power_goal),
        "robust": decision.prospect(*args, rule, config.power_goal),
    }


def first(rows: list[dict], field: str, goal: float) -> int | None:
    """First separately simulated budget with lower limit at least goal."""
    return min((r["repeats"] for r in rows if r[field]["lower"] >= goal), default=None)
