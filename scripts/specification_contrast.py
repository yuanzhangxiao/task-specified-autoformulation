"""Evidence from a frozen ODE forecast difference on separate observation events.

The affine assumption concerns the *observed rollouts*. In particular, columns
of a local nonlinear sensitivity matrix do not establish the required span.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import erfcx, log_ndtr

Array = np.ndarray


def whiten(time: Array, columns: Array, sigma: float, length: float) -> Array:
    """Whiten one event under stationary exponential covariance or iid errors."""
    time, x = np.asarray(time, float), np.asarray(columns, float)
    if (
        time.ndim != 1
        or not time.size
        or not np.isfinite(time).all()
        or not np.all(np.diff(time) > 0)
        or x.ndim != 2
        or x.shape[0] != time.size
        or not np.isfinite(x).all()
        or not np.isfinite([sigma, length]).all()
        or sigma <= 0
        or length < 0
    ):
        raise ValueError("Expected ordered times, aligned finite data and valid noise")
    z = x / sigma
    if length:
        dt = np.diff(time)[:, None] / length
        z[1:] = (z[1:] - np.exp(-dt) * z[:-1]) / np.sqrt(-np.expm1(-2 * dt))
    if not np.isfinite(z).all():
        raise ValueError("Ill-conditioned observation covariance")
    return z


def log_bf(
    score: Array | float,
    information: Array | float,
    mean: Array | float = 1.0,
    sd: Array | float = 0.0,
    positive: bool = False,
) -> Array:
    """Log BF against zero for a normal, optionally positive, or point effect."""
    s, i, m, t = np.broadcast_arrays(
        *(np.asarray(v, float) for v in (score, information, mean, sd))
    )
    if (
        not all(np.isfinite(x).all() for x in (s, i, m, t))
        or (i < 0).any()
        or ((i == 0) & (s != 0)).any()
        or (t < 0).any()
        or (positive and (m < 0).any())
        or (positive and ((m == 0) & (t == 0)).any())
    ):
        raise ValueError("Invalid score, information or effect prior")
    v = t**2
    den = 1 + v * i
    result = (2 * m * s - m**2 * i + v * s**2) / den
    result = 0.5 * (result - np.log1p(v * i))
    if positive:
        # For a negative posterior mean, avoid cancellation with the Gaussian tail.
        u = m / np.where(t == 0, 1, t)
        w = (u + t * s) / np.sqrt(den)
        tail = np.log(erfcx(np.maximum(-w, 0) / np.sqrt(2)) / 2)
        negative = tail - 0.5 * (u**2 + np.log(den))
        shifted = np.where(w < 0, negative, result + log_ndtr(w))
        result = np.where(t == 0, result, shifted - log_ndtr(u))
    if not np.isfinite(result).all():
        raise ValueError("Effect or precision exceeds numerical range")
    return np.where(i == 0, 0.0, result)


@dataclass(frozen=True)
class Contrast:
    """Sufficient statistics on the orthogonal complement of shared responses."""

    score: float
    information: float
    unadjusted: float
    rank: int
    status: str


def contrast(residual: Array, effect: Array, common: Array) -> Contrast:
    """Remove shared, adjustable forecast components after joint whitening."""
    r, d, n = (np.asarray(v, float) for v in (residual, effect, common))
    if (
        r.ndim != 1
        or not r.size
        or d.shape != r.shape
        or n.ndim != 2
        or len(n) != len(r)
        or not all(np.isfinite(x).all() for x in (r, d, n))
    ):
        raise ValueError("Invalid whitened forecast contrast")
    norms = np.linalg.norm(n, axis=0)
    keep = norms > 0
    q, values, _ = np.linalg.svd(n[:, keep] / norms[keep], full_matrices=False)
    tol = np.finfo(float).eps * max(n.shape)
    rank = int(np.count_nonzero(values > tol * values.max(initial=0)))
    q = q[:, :rank]
    # A near-degeneracy is descriptive, never evidence of a structural equality.
    diff = d - q @ (q.T @ d)
    info, raw = float(diff @ diff), float(d @ d)
    if not np.isfinite([raw, info]).all():
        raise ValueError("Nonfinite forecast energy")
    if not np.any(d):
        return Contrast(0.0, 0.0, 0.0, rank, "identical")
    if info <= (10 * tol) ** 2 * raw:
        return Contrast(0.0, 0.0, raw, rank, "indistinguishable_at_precision")
    score = float(diff @ (r - q @ (q.T @ r)))
    return Contrast(score, info, raw, rank, "distinguishable")
