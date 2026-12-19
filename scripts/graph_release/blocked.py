"""Rank the same residual proposals by transfer of their linear coefficients.

Only for nomination. The operators and nonlinear seeds were chosen with all
training events. This is not an unbiased validation measurement.
"""

from __future__ import annotations

import numpy as np

from autoformalism.staged_topology import content_hash

from . import flow_revision, flow_terms


def errors(x: np.ndarray, y: np.ndarray, sizes: np.ndarray) -> np.ndarray | None:
    """Fit all but one event at fixed operator choices, then predict that block.

    Solve the small downdated normal equations when well conditioned, otherwise
    refit directly on the complementary rows. Use no observations outside train.
    """
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or sizes.ndim != 1
        or len(sizes) < 2
        or sizes.dtype.kind not in "iu"
        or min(sizes) < 1
        or sum(map(int, sizes)) != len(x)
        or not x.shape[1]
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid blocked design")
    g = x.T @ x
    b = x.T @ y
    result = []
    start = 0
    for count in sizes:
        end = start + int(count)
        a, d = x[start:end], y[start:end]
        q = g - a.T @ a
        r = b - a.T @ d
        # Test against the original scale to catch near-total cancellation.
        small = np.linalg.eigvalsh(q)[0]
        if small > 1e-6 * float(np.trace(g)):
            w = np.linalg.solve(q, r)
        else:
            keep = np.r_[0:start, end : len(x)]
            m = x[keep]
            w, _, rank, _ = np.linalg.lstsq(m, y[keep], rcond=1e-9)
            if rank < x.shape[1]:
                return None
        gap = a @ w - d
        result.append(float(gap @ gap / count))
        start = end
    loss = np.array(result)
    if not np.isfinite(loss).all():
        raise ArithmeticError("Nonfinite omitted increment loss")
    return loss


def equation(rows: list, info: dict, rule: str, eq: dict) -> float | None:
    block = flow_terms.columns(rows, info, eq["output"], rule, flow_revision._terms(eq))
    residual = errors(block.x, block.delta, block.sizes)
    if residual is None:
        return None
    scale = float(np.mean(np.add.reduceat(block.delta**2, block.starts) / block.sizes))
    # Constant observations give a perfect score only for a constant forecast.
    if scale == 0.0:
        return 0.0 if not np.any(residual) else None
    value = float(np.mean(residual) / scale)
    return value if np.isfinite(value) else None


def order(proposals: list[dict], rows: list[dict], info: dict) -> dict:
    """Minimize mean normalized held-block error within the proposed list."""
    memo = {}
    scores = []
    for m in proposals:
        parts = []
        for eq in m["equations"]:
            key = content_hash(
                [m["rule"], eq["output"], [(t["atom"], t["seed"]) for t in eq["terms"]]]
            )
            if key not in memo:
                try:
                    memo[key] = equation(rows, info, m["rule"], eq)
                except (ArithmeticError, np.linalg.LinAlgError):
                    memo[key] = None
            parts.append(memo[key])
        scores.append(float(np.mean(parts)) if None not in parts else None)

    def rank(i):
        return (scores[i] is None, scores[i], proposals[i]["cost"], i)

    return {
        "order": sorted(range(len(proposals)), key=rank),
        "scores": scores,
        "unique_equations": len(memo),
        "incomplete": scores.count(None),
    }
