"""Uniform AR(1) likelihood bounds and uncertainty outside a finite roster."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bayes, innovations


@dataclass(frozen=True)
class Range:
    """Bounds on the best achievable innovation RSS and thus its log likelihood."""

    lower: np.ndarray
    possible: np.ndarray
    log_upper: np.ndarray
    rank_fallbacks: int


def profile(
    y, branch: bayes.Branch, lengths: tuple[int, ...], *, cells: int = 32
) -> Range:
    """Enclose an unknown continuous correlation without fixing it on a grid.

    Worker batches share the same design. In each correlation cell, bound how
    much *any* coefficient refit can change the projected residual. Always take
    the stronger of the cell certificate and the global lag relaxation.
    """
    if type(cells) is not int or cells < 1:
        raise ValueError("Expected positive cell count")
    d, _, ix = innovations._layout(y, branch, lengths)
    p = branch.loadings
    if branch.envelope is not None:
        p = np.column_stack((p, branch.envelope))
    # Identical columns can be removed exactly. Keep all other columns.
    p = np.unique(p, axis=1)
    current, previous = d[..., ix], d[..., ix - 1]
    a, b = p[ix], p[ix - 1]
    n = len(ix)
    relaxed = innovations.upper(y, branch, lengths)
    coarse = n * np.exp(-2 * relaxed / n - 1)
    lo = np.full(d.shape[:-1], np.inf)
    hi = np.full_like(lo, np.inf)
    h = 1.0 / cells
    norm_b = np.linalg.norm(b, 2) if b.shape[1] else 0.0
    uncertain = 0
    for i in range(cells):
        c = -1.0 + (2 * i + 1) * h
        m = a - c * b
        rhs = current - c * previous
        left, s, right = np.linalg.svd(m, full_matrices=False)
        if m.shape[1] and (
            m.shape[1] > n or s[-1] <= h * norm_b + 1e-12 * max(1.0, s[0])
        ):
            # A zero coefficient always supplies a feasible residual.
            uncertain += 1
            lo = np.zeros_like(lo)
            hi = np.minimum(hi, (rhs**2).sum(axis=-1))
            continue
        theta = ((rhs @ left) / s) @ right if len(s) else np.zeros((*rhs.shape[:-1], 0))
        residual = rhs - theta @ m.T
        slope = previous - theta @ b.T
        norm_sq = (slope**2).sum(axis=-1)
        step = np.divide(
            (residual * slope).sum(axis=-1),
            norm_sq,
            out=np.zeros_like(norm_sq),
            where=norm_sq > 0,
        )
        frozen = np.sum(
            (residual - np.clip(step, -h, h)[..., None] * slope) ** 2, axis=-1
        )
        hi = np.minimum(hi, frozen)
        if len(s):
            projection = h * (
                np.sqrt(norm_sq)
                + norm_b * np.linalg.norm(residual, axis=-1) / (s[-1] - h * norm_b)
            )
            frozen = frozen - projection**2
        lo = np.minimum(lo, frozen)
    # Conservative roundoff cushion, not a verified interval arithmetic library.
    margin = 1e-10 * (1.0 + np.sum(d * d, axis=-1))
    lower = np.maximum(0.0, np.maximum(lo, coarse) - margin)
    if np.any(lower > hi + margin):
        raise ArithmeticError("Likelihood bounds crossed")
    with np.errstate(divide="ignore"):
        log_cap = -0.5 * n * (1.0 + np.log(lower / n))
    return Range(lower, hi, log_cap, uncertain)


def open_interval(
    named_probability, outside_probability
) -> tuple[np.ndarray, np.ndarray]:
    """Sharp partial identification given no truth labels for outside models."""
    x, o = np.broadcast_arrays(
        np.asarray(named_probability, float), np.asarray(outside_probability, float)
    )
    if (
        not np.isfinite([x, o]).all()
        or min(x.min(), o.min()) < 0
        or max(x.max(), o.max()) > 1.0 + 1e-12
    ):
        raise ValueError("Invalid probabilities")
    o = np.clip(o, 0.0, 1.0)
    lo = (1.0 - o) * np.clip(x, 0.0, 1.0)
    return lo, np.minimum(1.0, lo + o)
