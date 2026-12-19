"""Pre-outcome bounds on Brier risk from distances between issued ODE forecasts.

For a finite point mixture with identity covariance the required pair integrals
are one-dimensional, including for long multivariate events. No outcomes,
posterior samples, fixed significance cutoff or test labels enter these bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr

from . import projection


@dataclass(frozen=True)
class Grid:
    edges: np.ndarray
    masses: np.ndarray
    tails: float

    @classmethod
    def make(cls, bins: int) -> Grid:
        if type(bins) is not int or not 16 <= bins <= 65536:
            raise ValueError("Use 16 to 65536 intervals")
        x = np.linspace(-8.0, 8.0, bins + 1)
        return cls(x, np.diff(ndtr(x)), float(2 * ndtr(-8.0)))


def _sech(u: np.ndarray) -> np.ndarray:
    v = np.exp(-np.abs(u))
    return 2 * v / (1 + v * v)


def pair(grid: Grid, a: float, b: float, distance: float) -> tuple[float, float]:
    """Bound integral of h(a p,b q), h(u,v)=uv/(u+v), d=normal mean gap."""
    if not (0 < a <= 1 and 0 < b <= 1 and np.isfinite(distance) and distance >= 0):
        raise ValueError("Need positive masses and a finite distance")
    cap = a * b / (a + b)
    if distance == 0:
        return cap, cap
    if distance > 74:
        # Avoid an underflowing exp in a very well-separated experiment.
        return 0.0, min(cap, 1e-290)
    factor = 0.5 * np.sqrt(a) * np.sqrt(b) * np.exp(-(distance**2) / 8)
    v = 0.5 * (distance * grid.edges + np.log(a) - np.log(b))
    endpoints = _sech(v)
    lower = np.minimum(endpoints[:-1], endpoints[1:]) @ grid.masses
    top = np.maximum(endpoints[:-1], endpoints[1:])
    top[(v[:-1] <= 0) & (v[1:] >= 0)] = 1
    lo = max(factor * lower, cap * np.exp(-(distance**2) / 4))
    hi = min(cap, factor * (top @ grid.masses + grid.tails))
    return float(min(lo, cap)), float(max(hi, min(lo, cap)))


def _couple(left: np.ndarray, right: np.ndarray, gain: np.ndarray) -> float:
    """Maximum certified pairwise information loss via a small transport LP.

    Any coupling yields a lower bound. Trim solver tolerances to a subcoupling.
    The remaining mass can always be coupled, with nonnegative contribution.
    """
    n, m = gain.shape
    if n == 1 or m == 1:
        return float(left @ gain @ right)
    # Omit the last redundant column balance. A failed LP keeps the independent plan.
    constraints = np.vstack(
        (np.kron(np.eye(n), np.ones(m)), np.tile(np.eye(m)[:-1], (1, n)))
    )
    p = linprog(
        -gain.ravel(),
        A_eq=constraints,
        b_eq=np.r_[left, right[:-1]],
        bounds=(0, None),
        method="highs",
    )
    independent = float(left @ gain @ right)
    if not p.success or not np.isfinite(p.x).all():
        return independent
    t = np.maximum(0, p.x.reshape(n, m))
    t *= (left / np.maximum(left, t.sum(axis=1)))[:, None]
    t *= (right / np.maximum(right, t.sum(axis=0)))[None, :]
    return max(independent, float(np.sum(gain * t)))


def _merge(means, weights):
    u, ix = np.unique(means, axis=0, return_inverse=True)
    return u, np.bincount(ix.reshape(-1), weights=weights)


def bounds(law: projection.Mixture, labels: np.ndarray, *, bins: int = 2048) -> dict:
    """Expected squared error of a statement probability, conditional on the roster.

    The interval concerns a future draw from this particular Gaussian mixture.
    It is not a confidence interval or a lower bound on mechanism truth.
    """
    labels = np.asarray(labels)
    if labels.dtype != bool or labels.shape != law.sd.shape or not np.all(law.sd == 1):
        raise ValueError("Need a binary label for each unit-noise component")
    if not labels.any() or labels.all():
        return {"status": "missing_comparison"}
    grid = Grid.make(bins)
    weights = np.exp(law.log_weights)
    if np.any(weights == 0):
        return {"status": "prior_precision"}
    x, w = _merge(law.means[labels], weights[labels])
    y, v = _merge(law.means[~labels], weights[~labels])
    p, q = float(w.sum()), float(v.sum())
    cap = p * q
    if cap < 1e-240:
        return {"status": "prior_precision"}
    lower_pairs = np.empty((len(x), len(y)))
    upper_sum = 0.0
    nearest = np.inf
    for i, xi in enumerate(x):
        for j, yj in enumerate(y):
            d = float(np.linalg.norm(xi - yj))
            nearest = min(nearest, d)
            lower_pairs[i, j] = pair(grid, p, q, d)[0]
            upper_sum += pair(grid, w[i], v[j], d)[1]
    lower = min(_couple(w / p, v / q, lower_pairs), cap)
    upper = max(lower, min(cap, upper_sum))
    return {
        "status": "conditional_on_named_models",
        "bins": bins,
        "distinct_forecasts_by_side": [len(x), len(y)],
        "prior": p,
        "prior_brier": cap,
        "lower_brier": lower,
        "upper_brier": upper,
        "fraction_resolved_lower": 1 - upper / cap,
        "fraction_resolved_upper": 1 - lower / cap,
        "nearest_sd": nearest,
        "minimax_binary_error_floor": float(ndtr(-0.5 * nearest)),
    }
