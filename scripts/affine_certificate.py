"""Lower bounds for fixed designs with nonnegative columns and coefficients."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def nonnegative_lower(design: np.ndarray, goal: np.ndarray) -> float:
    """Lower-bound min ||goal - design @ gains||² for gains >= 0.

    A cheap NNLS solution supplies a *trial* dual direction. The bound uses
    only dual feasibility. Shifting down every component enforces X.T @ v <= 0
    for nonnegative X, even with rank deficiency or a poor trial. Failure to
    establish feasibility yields zero. Standard floating point with protective
    padding is assumed, rather than certified machine interval arithmetic.
    """
    x, b = np.asarray(design, float), np.asarray(goal, float)
    if (
        x.ndim != 2
        or not x.size
        or b.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
        or (x < 0).any()
    ):
        raise ValueError("Need aligned finite data and a nonnegative design")
    n, m = x.shape
    guard = 32 * (n + m + 1) * np.finfo(float).eps
    if guard > 1e-3:
        return 0.0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Column scaling changes neither the cone nor its dual.
            size = x.max(axis=0)
            x = x[:, size > 0] / size[size > 0]
            v = b.copy()
            if x.shape[1]:
                v -= x @ nnls(x, b)[0]
                shift = (x.T @ v / x.sum(axis=0)).max()
                v -= max(0.0, shift) + guard * max(1.0, abs(v).max())
                if np.any(x.T @ v > -guard * (x.T @ abs(v)) / 4):
                    return 0.0
            value = 2 * (v @ b) - (v @ v)
            padding = guard * (1 + b @ b + v @ v)
            if np.isfinite([value, padding]).all():
                return max(0.0, float(value - padding))
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        pass
    return 0.0


def readout_lower(
    design: np.ndarray, observed: np.ndarray, offset: np.ndarray, sd: float
) -> float:
    """Bound post-initial, equally weighted event NMSE at fixed upstream curves.

    The solver can append intervention rows and impose additional constraints.
    They restrict the feasible gains and are absent from the objective.
    """
    x, y, c = (np.asarray(v, float) for v in (design, observed, offset))
    if (
        y.ndim != 2
        or not y.size
        or y.shape[1] < 2
        or x.ndim != 2
        or len(x) < y.size
        or c.shape != (len(x),)
        or not np.isfinite(sd)
        or sd <= 0
    ):
        raise ValueError("Need aligned event blocks and a positive normalization")
    use = np.arange(y.size).reshape(y.shape)[:, 1:].ravel()
    goal = (y[:, 1:].ravel() - c[use]) / sd
    return nonnegative_lower(x[use], goal) / len(use)
