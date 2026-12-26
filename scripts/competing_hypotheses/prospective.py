"""Synthetic stress tests of the nominated public-design alternatives.

This module has no access to measured target values. The conditional model is
a finite collection of fixed means for new measurements. Structural labels
refer to the generating settings, not to a claim of biological causation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from scripts.graph_release.bayes import normalize
from scripts.pathway_assessment import inference, questions

from .evaluation import ALPHA, restrict
from .proximity import Design


def masses(d: Design, mask: np.ndarray) -> np.ndarray:
    """Half the prior for the reference, half equally divided over failure patterns."""
    if (
        mask.shape != (len(d.points),)
        or mask.dtype != bool
        or not mask[0]
        or mask.sum() < 2
    ):
        raise ValueError("Need reference and opposition for a probability comparison")
    patterns = [p.fails for i, p in enumerate(d.points) if mask[i] and i]
    counts = Counter(patterns)
    return np.array([0.5, *[0.5 / len(counts) / counts[t] for t in patterns]])


@dataclass(frozen=True)
class Projection:
    """Coordinates of fixed means with the common reference subtracted."""

    directions: np.ndarray
    shared: int
    aliases: tuple[tuple[int, ...], ...]


def compress(d: Design) -> Projection:
    """Retain a common superset of the contrast space, including small directions.

    Keep every column of a reduced QR of distinct nonzero mean differences.
    Extra directions, even if numerically redundant, do not invalidate either
    chi-square check. They only affect the allocation of residual dimensions.
    """
    delta = np.column_stack([p.mean - d.points[0].mean for p in d.points])
    unique, group = np.unique(delta, axis=1, return_inverse=True)
    aliases = tuple(
        tuple(map(int, np.flatnonzero(group == k))) for k in range(unique.shape[1])
    )
    nonzero = unique[:, np.any(unique != 0, axis=0)]
    q = np.linalg.qr(nonzero, mode="reduced")[0]
    values = delta.T @ q
    if not np.allclose(q.T @ q, np.eye(q.shape[1]), rtol=0, atol=1e-10):
        raise ArithmeticError("Unstable common residual projection")
    residual = np.linalg.norm(q @ values.T - delta, axis=0)
    if np.any(residual > 1.0e-9 * np.maximum(1, np.linalg.norm(delta, axis=0))):
        raise ArithmeticError("Lost mean differences")
    for ids in aliases:
        values[list(ids)] = values[ids[0]]
    return Projection(values, delta.shape[0] - q.shape[1], aliases)


def _tail(x: np.ndarray, df: int) -> np.ndarray:
    return chi2.sf(x, df) if df else np.ones_like(x)


def evidence(
    d: Design,
    geom: Projection,
    prior: np.ndarray,
    noise: float,
    observed: np.ndarray,
    orthogonal_squared: np.ndarray,
) -> inference.Evidence:
    """Given projected whitened measurements and squared orthogonal norms."""
    k, r = geom.directions.shape
    if (
        not np.isfinite(noise)
        or noise <= 0
        or observed.ndim != 2
        or not len(observed)
        or observed.shape[1] != r
        or orthogonal_squared.shape != (len(observed),)
        or not np.isfinite(observed).all()
        or not np.isfinite(orthogonal_squared).all()
        or np.any(orthogonal_squared < 0)
        or prior.shape != (k,)
        or not np.all(prior > 0)
        or not np.isfinite(prior).all()
        or k != len(d.points)
    ):
        raise ValueError("Invalid synthetic evidence design")
    sq = np.column_stack(
        [np.sum((observed - x / noise) ** 2, axis=1) for x in geom.directions]
    )
    log_prior = normalize(np.log(prior))
    common = _tail(orthogonal_squared, geom.shared)
    tails = _tail(sq, r)
    keep = (common[:, None] >= ALPHA / 2) & (tails >= ALPHA / 2)
    return inference.Evidence(
        tuple(p.name for p in d.points),
        geom.aliases,
        log_prior,
        normalize(log_prior - 0.5 * sq),
        geom.shared,
        (r,) * k,
        common,
        tails,
        keep,
    )


def make_metrics(values: questions.Answer, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Use raw posterior scores on every replicate. Report abstentions separately."""
    p = values.conditional
    if p is None:
        raise ValueError("The test needs complete labels")
    issued = ~np.isin(values.status, ("no_family_survives", "untested"))
    return {
        "true": truth,
        "brier_sum": (p - truth) ** 2,
        "wrong_above_95": (p >= 0.95) & ~truth,
        "issued_wrong_above_95": (p >= 0.95) & ~truth & issued,
        "issued_false": ~truth & issued,
        "wrong_below_05": (p <= 0.05) & truth,
        "support": values.status == "support",
        "challenge": values.status == "challenge",
        "wrong_support": (values.status == "support") & ~truth,
        "wrong_challenge": (values.status == "challenge") & truth,
        "no_survivor": values.status == "no_family_survives",
        "unresolved": values.status == "unresolved",
        "untested": values.status == "untested",
    }


def totals(metrics: dict[str, np.ndarray], select: np.ndarray) -> dict:
    return {
        k: float(v[select].sum()) if v.dtype.kind == "f" else int(v[select].sum())
        for k, v in metrics.items()
    }


def experiment(
    d: Design, geom: Projection, noise: float, n: int, seed: list[int]
) -> dict:
    """Generate paired conditional measurements from the full working distribution."""
    if n < 1 or not np.isfinite(noise) or noise <= 0:
        raise ValueError("Invalid replicate count or noise")
    keep = np.array([p.deletion for p in d.points])
    full = np.ones(len(d.points), bool)
    prior = masses(d, full)
    rng = np.random.default_rng(seed)
    truth = rng.choice(len(prior), n, p=prior)
    obs = geom.directions[truth] / noise + rng.standard_normal(
        (n, geom.directions.shape[1])
    )
    shared = rng.chisquare(geom.shared, n) if geom.shared else np.zeros(n)
    fit = evidence(d, geom, prior, noise, obs, shared)
    common = fit.survives[:, keep].any(axis=1)
    strata = {
        "reference": truth == 0,
        "existing": (truth != 0) & keep[truth],
        "added": ~keep[truth],
    }
    results = {}
    for arm, mask in (("deletion", keep), ("expanded", full)):
        labels = {k: np.array([k not in p.fails for p in d.points]) for k in d.keys}
        ev = fit if mask.all() else restrict(fit, mask, masses(d, mask))
        included = {k: tuple(map(bool, v[mask])) for k, v in labels.items()}
        report = questions.summarize(ev, included)
        labels["entire"] = np.arange(len(mask)) == 0
        parts = {}
        any_error = np.zeros(n, bool)
        for k, value in (report.components | {"entire": report.entire}).items():
            metrics = make_metrics(value, labels[k][truth])
            any_error |= metrics["wrong_support"] | metrics["wrong_challenge"]
            parts[k] = metrics
        if (any_error & mask[truth] & fit.survives[np.arange(n), truth]).any():
            raise ArithmeticError("The true hypothesis survived a false decision")
        hierarchy = {}
        for name, ids in strata.items():
            hierarchy[name] = {
                "count": int(ids.sum()),
                "any_error": int(any_error[ids].sum()),
                "whole": totals(parts["entire"], ids),
            }
        all_rows = np.ones(n, bool)
        results[arm] = {
            "n": n,
            "any_error": int(any_error.sum()),
            "common_nonempty": int(common.sum()),
            "common_brier_sum": float(parts["entire"]["brier_sum"][common].sum()),
            "metrics": {k: totals(x, all_rows) for k, x in parts.items()},
            "by_truth": hierarchy,
        }
    return results
