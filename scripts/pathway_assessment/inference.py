"""Compare graphs on one shared, whitened observation vector per repetition.

The Gaussian prior marginalizes coefficients. The confidence set separately
allows arbitrary coefficients, including nuisance directions in the envelope.
This module has no knowledge of signal names or of a particular intervention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from scripts.graph_release import bayes

from .geometry import basis, equal_covariance

Bank = tuple[bayes.Branch, ...]


def _columns(branch: bayes.Branch) -> np.ndarray:
    """Coordinates a branch can fit, including optional certification slack."""
    if branch.envelope is None:
        return branch.loadings
    return np.column_stack((branch.loadings, branch.envelope))


def _equals(bank: Bank) -> tuple[tuple[int, ...], ...]:
    """Compare registered Gaussian predictive laws, never realized scores."""
    groups: list[list[int]] = []
    for i, b in enumerate(bank):
        for group in groups:
            a = bank[group[0]]
            if np.array_equal(a.mu, b.mu) and equal_covariance(a.loadings, b.loadings):
                group.append(i)
                break
        else:
            groups.append([i])
    return tuple(tuple(g) for g in groups)


def _tail(residual: np.ndarray, df: int) -> np.ndarray:
    if df == 0:
        return np.ones(residual.shape[0])
    rss = np.einsum("ij,ij->i", residual, residual)
    return chi2.sf(rss, df)


@dataclass(frozen=True)
class Evidence:
    """Rows are repetitions, columns are alternative graphs in registered order."""

    names: tuple[str, ...]
    aliases: tuple[tuple[int, ...], ...]
    log_prior: np.ndarray
    log_mass: np.ndarray
    common_df: int
    branch_df: tuple[int, ...]
    common_p: np.ndarray
    branch_p: np.ndarray
    survives: np.ndarray

    def reweight(self, probabilities: np.ndarray) -> np.ndarray:
        """Sensitivity analysis with fixed predictions and new positive weights."""
        p = np.asarray(probabilities, dtype=float)
        if p.shape != self.log_prior.shape or (p <= 0).any():
            raise ValueError("One positive weight per alternative is required")
        return np.exp(bayes.normalize(self.log_mass - self.log_prior + np.log(p)))


def compare(
    bank: Bank,
    observations: np.ndarray,
    *,
    probabilities: np.ndarray,
    alpha: float,
) -> Evidence:
    """Joint analysis of predeclared predictions with independent unit errors.

    Supply a batch with exactly one row per repetition (also for one run).
    Stack different times, outputs and events across columns. Whiten all
    predictions, directions and observations by the same known error law.
    """
    if not bank or not 0 < alpha < 1:
        raise ValueError("Need a bank and 0 < alpha < 1")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(bank),) or (p <= 0).any():
        raise ValueError("One positive weight per alternative is required")
    prior = bayes.normalize(np.log(p))
    y = np.asarray(observations, dtype=float)
    if not y.size or y.ndim != 2:
        raise ValueError("Supply a nonempty batch")
    log_likelihood, _ = bayes.model_scores(bank, y)
    aliases = _equals(bank)
    for group in aliases:
        # Exactly equal predictive laws must also have equal numerical scores.
        log_likelihood[:, list(group)] = log_likelihood[:, [group[0]]]
    log_mass = bayes.normalize(prior + log_likelihood)

    origin = bank[0].mu
    directions = [b.mu - origin for b in bank]
    directions.extend(_columns(b) for b in bank)
    # All means lie in origin + span(Q). No statistical rank selection.
    q = basis(np.column_stack(directions))
    common_df = len(origin) - q.shape[1]
    centered = y - origin
    coordinates = centered @ q
    common = _tail(centered - coordinates @ q.T, common_df)
    degrees, tails = [], []
    for b in bank:
        delta = coordinates - (b.mu - origin) @ q
        original = basis(_columns(b))
        if original.shape[1] > q.shape[1]:
            raise ArithmeticError("Nuisance dimensions exceed joint space")
        projected = q.T @ original
        if not np.allclose(
            projected.T @ projected, np.eye(original.shape[1]), atol=1e-10, rtol=0
        ):
            raise ArithmeticError("Branch span is outside the joint space")
        nuisance = np.linalg.qr(projected, mode="reduced")[0]
        df = q.shape[1] - nuisance.shape[1]
        degrees.append(df)
        tails.append(_tail(delta - (delta @ nuisance) @ nuisance.T, df))
    branch = np.column_stack(tails)
    if not np.isfinite(branch).all() or not np.isfinite(common).all():
        raise ArithmeticError("Non-finite confidence calculation")
    # No correction over graphs or statements. Any false decisive answer
    # requires losing the true branch in at least one of these two tests.
    keep = (common[:, None] >= alpha / 2) & (branch >= alpha / 2)
    return Evidence(
        tuple(b.name for b in bank),
        aliases,
        prior,
        log_mass,
        common_df,
        tuple(degrees),
        common,
        branch,
        keep,
    )


def fixed_precision_power(
    distance: float, *, common_df: int, branch_df: int, alpha: float
) -> float:
    """Exact probability of dropping a rival when truth lies in the union span.

    Distance is to the rival's tested affine space in whitened coordinates.
    Use the actual nuisance superset, including any extra completion columns.
    """
    from scipy.stats import ncx2

    if (
        not np.isfinite(distance)
        or distance < 0
        or min(branch_df, common_df) < 0
        or not 0 < alpha < 1
        or (not branch_df and distance)
    ):
        raise ValueError("Invalid distance, dimensions or error budget")
    common = alpha / 2 if common_df else 0.0
    branch = 0.0
    if branch_df:
        cutoff = chi2.isf(alpha / 2, branch_df)
        branch = ncx2.sf(cutoff, branch_df, distance**2)
    return float(common + (1 - common) * branch)
