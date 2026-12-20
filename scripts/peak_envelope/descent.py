"""Take a bounded step only if all selected blocks improve by simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Step:
    direction: np.ndarray
    worst: float
    lower: float
    slope: float
    success: bool


def propose(blocks, p, bounds, radius):
    """Minimize the worst relative squared loss of the affine predictions.

    Each block contains [residual, derivative columns]. Keep the common
    denominator for each block fixed during this subproblem. At the current
    coefficients the worst ratio is always one.
    """
    lo, hi = map(np.asarray, bounds)
    n = len(p)
    if not blocks or radius <= 0 or not (np.all(lo <= p) and np.all(p <= hi)):
        raise ValueError("Expected a feasible start, residuals and positive radius")
    h = []
    g = []
    for raw in blocks:
        if raw.ndim != 2 or raw.shape[1] != n + 1 or not np.isfinite(raw).all():
            raise ValueError("Invalid residual block")
        # At zero the tolerance acts as a non-improvement floor, preventing
        # the algorithm from inventing gains on a perfectly explained block.
        scale = max(float(raw[:, 0] @ raw[:, 0]), 1.0e-18)
        gram = (raw.T @ raw) / scale
        g.append(gram[0, 1:])
        h.append(gram[1:, 1:])
    h = np.asarray(h)
    g = np.asarray(g)
    norm = np.maximum(
        1.0 / np.maximum(1.0, np.abs(p)),
        np.sqrt(np.diagonal(h, axis1=1, axis2=2).max(axis=0)),
    )
    low = np.maximum((lo - p) * norm, -radius)
    high = np.minimum((hi - p) * norm, radius)
    h = h / norm[:, None] / norm[None, :]
    g = g / norm

    def value(v):
        return 1.0 + 2 * (g @ v) + np.einsum("lij,i,j->l", h, v, v)

    def slope(v):
        return 2.0 * (g + h @ v)

    def diff(x):
        return x[-1] - value(x[:-1])

    def gradient(x):
        return np.column_stack((-slope(x[:-1]), np.ones(len(h))))

    start = np.r_[np.zeros(n), 1.0]
    sol = minimize(
        lambda x: x[-1],
        start,
        method="SLSQP",
        jac=lambda x: start,
        bounds=[*list(zip(low, high, strict=True)), (0.0, 1.0)],
        constraints={"type": "ineq", "fun": diff, "jac": gradient},
        options={"maxiter": 100, "ftol": 1.0e-11},
    )
    # A feasible vector already gives an upper bound, regardless of the exit.
    v = np.clip(sol.x[:-1], low, high)
    if not np.isfinite(v).all() or max(value(v)) > 1.0:
        v = np.zeros(n)
    q = value(v)
    # Any simplex vector gives a global lower bound for this convex *local*
    # problem. Minimize its tangent over the trust box coordinate by coordinate.
    weight = np.maximum(
        0.0, np.asarray(getattr(sol, "multipliers", np.zeros(len(h))))[: len(h)]
    )
    if not np.isfinite(weight).all() or not weight.sum() > 0:
        weight = np.eye(len(h))[int(q.argmax())]
    weight = weight / weight.sum()
    lin = weight @ slope(v)
    dual = float(weight @ q + np.minimum(lin * (low - v), lin * (high - v)).sum())
    return Step(
        v / norm,
        float(q.max()),
        max(dual, 0.0),
        float((2 * g @ v).max()),
        bool(sol.success),
    )


def solve(call, start, bounds, budget):
    """Backtrack with observed rather than extrapolated progress on all blocks."""
    if budget < 1:
        raise ValueError("No nonlinear evaluation budget")
    p = np.array(start, float)
    active = call(p)
    count = 1
    radius = 1.0
    steps = []
    stop = "budget"
    failed = 0
    last = None

    def losses(groups):
        return np.asarray([float(a[:, 0] @ a[:, 0]) for a in groups])

    while count < budget:
        initial = losses(active)
        step = propose(active, p, bounds, radius)
        last = {
            "upper": step.worst,
            "lower": step.lower,
            "slope": step.slope,
            "local_success": step.success,
        }
        if step.worst >= 1.0 - 1.0e-8 or step.slope >= 0:
            stop = (
                "stationary_in_affine_problem"
                if step.lower >= 1.0 - 1.0e-6
                else "no_step_found"
            )
            break
        factor = 1.0
        accepted = False
        while count < budget and factor >= 2.0**-12:
            qt = np.clip(p + factor * step.direction, *bounds)
            count += 1
            try:
                trial = call(qt)
                ratio = float(
                    (
                        1.0 + (losses(trial) - initial) / np.maximum(initial, 1.0e-18)
                    ).max()
                )
            except (ArithmeticError, np.linalg.LinAlgError):
                failed += 1
                ratio = np.inf
            if ratio <= 1.0 + 0.01 * factor * step.slope:
                steps.append(
                    {
                        **last,
                        "used": count,
                        "factor": factor,
                        "realized": ratio,
                        "point": qt.tolist(),
                        "losses": losses(trial).tolist(),
                    }
                )
                p, active = qt, trial
                radius = float(
                    np.clip(radius * (1.5 if factor == 1.0 else 0.5), 1.0e-6, 16.0)
                )
                accepted = True
                break
            factor *= 0.5
        if not accepted:
            if count < budget:
                stop = "backtrack_limit"
            break
    return {
        "steps": steps,
        "last": last,
        "calls": count,
        "failures": failed,
        "stop": stop,
    }
