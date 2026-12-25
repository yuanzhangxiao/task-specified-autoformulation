"""A sharp data-only check of an entire scalar constitutive function class.

Given exactly known features and an output interval [y_i-r_i,y_i+r_i] for
each point, find the smallest common expansion of every interval allowing
a shared L-Lipschitz response. Use the maximum norm for feature distance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm


@dataclass(frozen=True)
class Bound:
    error: float
    pair: tuple[int, int]
    feature_distance: float
    observed_gap: float
    allowed_gap: float


def gaussian_radii(sigma: np.ndarray, *, alpha: float) -> np.ndarray:
    """Simultaneous two-sided bounds, without needing independent output errors.

    Allocate alpha over every scalar response in the family of questions.
    The same band covers all pairs, all L and all exact feature sets.
    """
    s = np.asarray(sigma, float)
    if (
        not 0 < alpha < 1
        or not s.size
        or s.ndim != 1
        or not np.isfinite(s).all()
        or (s <= 0).any()
    ):
        raise ValueError("Need a valid tail budget and positive SD for all responses")
    return s * norm.isf(alpha / (2 * len(s)))


def bounds(
    x: np.ndarray,
    y: np.ndarray,
    *,
    slopes: tuple[float, ...],
    radii: np.ndarray | None = None,
    block: int = 256,
) -> list[Bound]:
    """Compute half the worst pair gap after subtracting both radii and Ld.

    Excluding zero distance pairs is incorrect. Equal arguments can have
    different observations even at arbitrarily large finite L.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.zeros_like(y) if radii is None else np.asarray(radii, float)
    if (
        x.ndim != 2
        or not x.size
        or y.shape != (len(x),)
        or r.shape != y.shape
        or block <= 0
        or not len(slopes)
        or min(slopes) < 0
        or (r < 0).any()
        or not all(np.isfinite(a).all() for a in (x, y, r, slopes))
    ):
        raise ValueError("Invalid samples, radii, slope grid or chunk size")
    best = [Bound(0.0, (0, 0), 0.0, 0.0, float(2 * r[0])) for _ in slopes]
    for start in range(0, len(x), block):
        end = min(start + block, len(x))
        d = cdist(x[start:end], x[:end], "chebyshev")
        diff = abs(y[start:end, None] - y[:end]) - r[start:end, None] - r[:end]
        for k, limit in enumerate(slopes):
            gap = diff - limit * d
            h, j = np.unravel_index(gap.argmax(), gap.shape)
            error = float(gap[h, j] / 2)
            if error > best[k].error:
                i = int(start + h)
                best[k] = Bound(
                    error,
                    (i, int(j)),
                    float(d[h, j]),
                    float(abs(y[i] - y[j])),
                    float(limit * d[h, j] + r[i] + r[j]),
                )
    return best


def standardized(x: np.ndarray, y: np.ndarray, slopes: tuple[float, ...]) -> list[dict]:
    """Descriptive panel comparison in population SDs, excluding constant axes."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or not x.size
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite paired measurements")
    sx = x.std(axis=0)
    sy = y.std()
    active = np.ptp(x, axis=0) > 0
    if not sy > 0 or np.ptp(y) == 0 or not active.any():
        raise ValueError("Need a varying feature and varying response")
    a = x[:, active] / sx[active]
    return [
        {"limit": limit, **asdict(b), "physical_error": float(sy * b.error)}
        for limit, b in zip(slopes, bounds(a, y / sy, slopes=slopes), strict=True)
    ]


def minimum_slopes(
    x: np.ndarray, y: np.ndarray, tolerances: tuple[float, ...], *, block: int = 256
) -> list[dict]:
    """Smallest standardized sensitivities at given worst errors in response SDs.

    Subtract before dividing by the SD, preserving tiny observed differences.
    A null value denotes impossibility even without a finite slope limit.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or not x.size
        or y.shape != (len(x),)
        or block < 1
        or not len(tolerances)
        or min(tolerances) < 0
        or not np.isfinite(tolerances).all()
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not y.std() > 0
    ):
        raise ValueError("Invalid shape or tolerance for sensitivity analysis")
    scales, sy = x.std(axis=0), y.std()
    best = np.zeros(len(tolerances))
    pairs = [(0, 0)] * len(tolerances)
    for start in range(0, len(x), block):
        end = min(start + block, len(x))
        d = np.zeros((end - start, end))
        for j in np.flatnonzero(np.ptp(x, axis=0) > 0):
            gap = abs(x[start:end, j, None] - x[:end, j]) / scales[j]
            np.maximum(d, gap, out=d)
        diff = abs(y[start:end, None] - y[:end]) / sy
        for i, tol in enumerate(tolerances):
            remaining = diff - 2 * tol
            ratio = np.full_like(d, np.inf)
            np.divide(remaining, d, where=d > 0, out=ratio)
            ratio[remaining <= 0] = 0
            h, k = np.unravel_index(ratio.argmax(), d.shape)
            if ratio[h, k] > best[i]:
                pairs[i] = (int(start + h), int(k))
                best[i] = ratio[h, k]
    return [
        {"tolerance": t, "pair": pair, "minimum": float(v) if np.isfinite(v) else None}
        for t, pair, v in zip(tolerances, pairs, best, strict=True)
    ]
