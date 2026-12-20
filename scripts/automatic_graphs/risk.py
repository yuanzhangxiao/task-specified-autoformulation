"""Group deletion in the local sensitivity model, used only inside training."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def deletion(residual: np.ndarray, jac: np.ndarray, sizes: Sequence[int]) -> np.ndarray:
    """Re-solve the linearized problem after deleting each whole event.

    Column equilibration uses the design only. Rank deficiency uses the
    minimum scaled displacement. For an affine curve full column rank on
    each complement gives exact unconstrained deletion losses. With active
    bounds or nonlinear coefficients these are only local diagnostics.
    """
    residual = np.asarray(residual, float)
    jac = np.asarray(jac, float)
    if (
        residual.ndim != 1
        or jac.ndim != 2
        or len(residual) != len(jac)
        or len(sizes) < 2
        or min(sizes) < 1
        or sum(sizes) != len(jac)
        or not np.isfinite(jac).all()
        or not np.isfinite(residual).all()
    ):
        raise ValueError("Misaligned or nonfinite sensitivity blocks")
    # Each event contributes its own mean squared error.
    weights = np.repeat(1 / np.sqrt(sizes), sizes)
    a, b = jac * weights[:, None], residual * weights
    scale = np.linalg.norm(a, axis=0)
    a /= np.where(scale > 0, scale, 1.0)
    losses = []
    for block in np.split(np.arange(len(residual)), np.cumsum(sizes)[:-1]):
        outside = np.ones(len(residual), bool)
        outside[block] = False
        step = np.linalg.lstsq(a[outside], -b[outside], rcond=1e-9)[0]
        predicted = b[block] + a[block] @ step
        losses.append(float(predicted @ predicted))
    return np.asarray(losses)


def compare(records: list[dict]) -> dict:
    """Use a paired one-standard-error parsimony rule, not an inferential test."""
    if not records:
        return {"chosen": None, "comparable": [], "minimum": None}
    values = np.array([r["deletion"] for r in records], float)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("No comparable event losses")
    best = np.argmin(values.mean(axis=1))
    differences = values - values[best]
    se = np.std(differences, axis=1, ddof=1) / np.sqrt(values.shape[1])
    contenders = np.flatnonzero(differences.mean(axis=1) <= se)
    index = min(contenders, key=lambda i: (records[i]["cost"], values[i].mean(), i))
    return {
        "chosen": records[index]["id"],
        "minimum": records[best]["id"],
        "comparable": [records[i]["id"] for i in contenders],
    }
