"""Lower bounds shared by nested readouts at fixed dynamics.

For x in a subspace formed by keeping some columns of X, the best loss is
at least that in the full span. Excluding a column increases the minimum
by b_j^2 / (G^-1)_jj for the full least-squares coefficient b_j and Gram G.
The largest such penalty is valid for any number of exclusions. We do not
sum the penalties. Column dependencies can make their sum optimistic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Floors:
    rss: np.ndarray
    solves: int
    fallback: bool


def _distinct(x: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A zero column cannot change the optimum. Merge exactly equal effects."""
    indices: list[int] = []
    keep: list[np.ndarray] = []
    for j in range(x.shape[1]):
        col = x[:, j]
        if not np.any(col):
            continue
        for k, i in enumerate(indices):
            if np.array_equal(col, x[:, i]):
                keep[k] |= active[:, j]
                break
        else:
            indices.append(j)
            keep.append(active[:, j].copy())
    if not indices:
        return x[:, :0], active[:, :0]
    return x[:, indices], np.column_stack(keep)


def bounds(
    x: np.ndarray, y: np.ndarray, allowed: np.ndarray, ids: np.ndarray
) -> Floors:
    """Bound many subsets and offsets from one small matrix inverse.

    Columns of y are alternative right-hand sides. Each row of allowed is
    one set of free coefficients, and ids selects its right-hand side.
    Return zero on poor conditioning. The finite-precision margin is a
    safeguard, not an interval-arithmetic proof for arbitrary BLAS kernels.
    """
    if (
        x.ndim != 2
        or y.ndim != 2
        or not y.size
        or len(y) != len(x)
        or allowed.ndim != 2
        or allowed.dtype.kind != "b"
        or allowed.shape[1] != x.shape[1]
        or ids.shape != (len(allowed),)
        or not ids.size
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= y.shape[1])
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid list of response designs")
    x, allowed = _distinct(x, allowed)
    n, p = x.shape
    fallback = Floors(np.zeros(len(ids)), 0, True)
    margin = 32 * np.finfo(float).eps * (n + p * p + 1) * (p + 1)
    if margin >= 0.001 or p > n:
        return fallback
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        nx, ny = np.linalg.norm(x, axis=0), np.linalg.norm(y, axis=0)
        if (
            not np.isfinite(nx).all()
            or not np.isfinite(ny).all()
            or np.any(nx < 1e-125)
            or np.any(ny > 1e125)
        ):
            return fallback
        if not p:
            return Floors((1 - margin) * ny[ids] ** 2, 0, False)
        a = x / nx
        t = y / np.maximum(ny, 1e-125)
    # Relax the joint Gram of [a, t_j] by subtracting a diagonal margin.
    # A rank guard prevents inferring precision from a redundant design.
    eye = np.eye(p)
    g = a.T @ a - margin * eye
    d = a.T @ t
    try:
        if np.linalg.eigvalsh(g)[0] <= margin:
            return fallback
        inv = np.linalg.inv(g)
    except np.linalg.LinAlgError:
        return fallback
    # A posteriori bound on inverse and coefficient errors from the residual.
    # Work in the infinity norm for the inverse and the 2-norm for each rhs.
    norm = float(np.linalg.norm(inv, np.inf))
    safety = 64 * np.finfo(float).eps * (p + 1) ** 2
    error = float(np.linalg.norm(eye - g @ inv, np.inf)) + safety * max(1.0, norm)
    if not np.isfinite(error) or error >= 0.05:
        return Floors(fallback.rss, 1, True)
    upper = norm / (1 - error)
    b = inv @ d
    mass = np.linalg.norm(b, axis=0)
    grad = np.linalg.norm(g @ b - d, axis=0) + safety * (1 + mass)
    miss = upper * grad
    # Complete the square at b, paying for an inexact solve.
    full = (
        1
        - margin
        - 2 * np.sum(d * b, axis=0)
        + np.sum(b * (g @ b), axis=0)
        - miss * grad
        - safety * (1 + mass) ** 2
    )
    diagonal = np.diag(inv) + upper * error
    if (diagonal <= 0).any() or not np.isfinite(full).all():
        return Floors(fallback.rss, 1, True)
    drop = np.maximum(np.abs(b) - miss, 0.0) ** 2 / diagonal[:, None]
    largest = np.where(allowed, 0.0, drop.T[ids]).max(axis=1)
    scaled = np.maximum(full[ids] + largest - margin, 0.0)
    # A rhs whose normalization underflowed has only the trivial bound.
    return Floors(scaled * np.where(ny[ids] >= 1e-125, ny[ids] ** 2, 0.0), 1, False)
