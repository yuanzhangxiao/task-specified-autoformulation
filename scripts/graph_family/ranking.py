"""Bound every one-edit local loss and solve the few competitive box problems."""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from . import edits, flow


def _box(
    matrix: np.ndarray, bias: np.ndarray, low: np.ndarray, high: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Feasible upper bound and a supporting-plane lower bound on a box."""
    fit = lsq_linear(matrix, -bias, bounds=(low, high), method="bvls", tol=1e-13)
    step = np.clip(fit.x, low, high)
    error = matrix @ step + bias
    gradient = 2 * matrix.T @ error
    feasible = float(error @ error)
    lo = feasible + float(gradient @ (np.where(gradient >= 0, low, high) - step))
    return feasible, max(0.0, lo), step


def shortlist(
    residual: np.ndarray,
    previous: np.ndarray,
    extra: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    keys: tuple[str, ...],
    *,
    keep: int = 2,
    ridge: float = 1e-6,
) -> dict:
    """Compare regularized local changes in the existing box and a unit new step.

    The final row includes both the perpendicular component of the proposed
    direction and the penalty for its coefficient. The other columns are zero
    in that row. All projections use the same factorization.
    """
    r, a, z = map(np.asarray, (residual, previous, extra))
    n = len(lo)
    if (
        r.ndim != 1
        or a.shape != (len(r), n)
        or z.shape != (len(r), len(keys))
        or hi.shape != lo.shape
        or not len(keys)
        or len(keys) != len(set(keys))
        or keep < 1
        or ridge <= 0
        or not np.isfinite(ridge)
        or any(not np.isfinite(g).all() for g in (r, a, z, lo, hi))
        or np.any(lo > 0)
        or np.any(hi < 0)
        or np.any(hi <= lo)
    ):
        raise ValueError("Invalid local problem")
    full = np.vstack(
        (np.column_stack((a, r)), np.c_[np.sqrt(ridge) * np.eye(n), np.zeros(n)])
    )
    q, tri = np.linalg.qr(full, mode="reduced")
    augmented = np.vstack([z, np.zeros((n, len(keys)))])
    coord = q.T @ augmented
    perp = augmented - q @ coord
    tail = np.sum(perp**2, axis=0) + ridge
    u = coord[-1]
    b = tri[-1, -1]
    opt = np.clip(-b * u / (u**2 + tail), -1, 1)
    relaxed = (b + opt * u) ** 2 + tail * opt**2
    matrix = np.pad(tri[:, :n], ((0, 1), (0, 1)))
    bias = np.r_[tri[:, -1], 0.0]
    zero, _, _ = _box(matrix[:, :n], bias, lo, hi) if n else (float(r @ r), 0.0, None)
    lows = np.r_[lo, -1.0]
    highs = np.r_[hi, 1.0]
    small = 1.0e-11 * max(1.0, float(r @ r))
    lower = relaxed.copy()
    solved = {}
    top = []
    for i in sorted(range(len(keys)), key=lambda j: (relaxed[j], keys[j])):
        if len(top) == keep and relaxed[i] > solved[top[-1]]["loss"] + small:
            break
        matrix[:-1, -1] = coord[:, i]
        matrix[-1, -1] = np.sqrt(tail[i])
        loss, bound, step = _box(matrix, bias, lows, highs)
        if not np.isfinite(loss) or relaxed[i] > loss + small:
            raise ValueError("Inconsistent linearized loss bound")
        lower[i] = max(lower[i], bound)
        solved[keys[i]] = {
            "loss": loss,
            "step": step.tolist(),
            "reduction": zero - loss,
        }
        top = sorted(solved, key=lambda k: (solved[k]["loss"], k))[:keep]
    bounds = dict(zip(keys, lower.tolist(), strict=True))
    ranked = sorted(lower)
    return {
        "screened": len(keys),
        "solved": len(solved),
        "no_edit": zero,
        "incumbent": float(r @ r),
        "ridge": ridge,
        "epsilon": small,
        "chosen": top,
        "fits": solved,
        "lower": bounds,
        "local_gap": [
            float(max(0.0, solved[k]["loss"] - ranked[j])) for j, k in enumerate(top)
        ],
    }


def propose(
    grid: flow.Inputs,
    y: np.ndarray,
    p: np.ndarray,
    terms: tuple[str, ...],
    live: np.ndarray,
    menu: tuple[str, ...],
    keep: int = 2,
) -> dict:
    """The retained direction is a ranking device. Nonlinear fits start at zero."""
    low, high = edits.bounds(terms)
    block = flow.linearize(grid, terms, p, menu)
    residual = grid.w * (block[:, 0] - y)
    scale = (high - low)[live] / 8
    a = block[:, 1 : 1 + len(p)][:, live] * scale * grid.w[:, None]
    z = block[:, 1 + len(p) :] * grid.w[:, None]
    lo = np.maximum(-1.0, (low - p)[live] / scale)
    hi = np.minimum(1.0, (high - p)[live] / scale)
    return shortlist(residual, a, z, lo, hi, menu, keep=keep)
