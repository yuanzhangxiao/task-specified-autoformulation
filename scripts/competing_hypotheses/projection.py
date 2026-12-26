"""Repair violations in a linear fit without clipping any predicted value."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import LinearConstraint, minimize


def correction(
    design: np.ndarray, gain: np.ndarray, lower: np.ndarray, rank: int
) -> np.ndarray | None:
    """Solve in fitted coordinates. None denotes a failed numerical attempt.

    If A=U S V' then moving fitted values by U h adds ||h||^2 to the
    residual sum of squares at a truncated least squares solution. Solve for
    the shortest such displacement satisfying the inequalities. A feasible
    optimum for a subset is optimal for all constraints if it passes every
    remaining row. Numerical tolerances and discarded directions remain.
    """
    fitted = design @ gain
    if (
        lower.shape != fitted.shape
        or not 0 <= rank <= min(design.shape)
        or np.any(np.isnan(lower) | np.isposinf(lower))
    ):
        raise ValueError("Invalid domain constraints")
    gap = lower - fitted
    if gap.max() <= 0:
        return gain
    if not rank:
        return None
    u, v, vt = np.linalg.svd(design, full_matrices=False)
    q = u[:, :rank]
    if v[rank - 1] <= 0:
        raise ValueError("Invalid retained rank")
    # A tiny interior margin prevents roundoff at a nonnegative boundary.
    # A structurally fixed zero must be permitted.
    movable = np.any(design != 0, axis=1)
    if np.any((gap > 0) & ~movable):
        return None
    rhs = gap + 2e-9 * movable
    delta = np.zeros(rank)
    active = []
    for _ in range(64):
        residual = rhs - q @ delta
        idx = int(np.argmax(residual))
        if residual[idx] <= 1e-10:
            result = gain + vt[:rank].T @ (delta / v[:rank])
            if np.isfinite(result).all() and np.all(design @ result >= lower):
                return result
            return None
        if idx in active:
            return None
        active.append(idx)
        sol = minimize(
            lambda h: 0.5 * float(h @ h),
            delta,
            jac=lambda h: h,
            constraints=LinearConstraint(q[active], rhs[active], np.inf),
            method="SLSQP",
            options={"ftol": 1e-11, "maxiter": 100},
        )
        if not sol.success:
            return None
        delta = sol.x
    return None


@dataclass
class Project:
    """Keep failed attempts visible in auditing and in the final sign screen."""

    counts: Counter = field(default_factory=Counter)

    def __call__(
        self, design: np.ndarray, gain: np.ndarray, lower: np.ndarray, rank: int
    ) -> np.ndarray:
        fixed = correction(design, gain, lower, rank)
        if fixed is None:
            self.counts["failed"] += 1
            return gain
        self.counts["unchanged" if fixed is gain else "adjusted"] += 1
        return fixed
