"""Conditional projection diagnostic for temperature balances with memory."""

from __future__ import annotations

from copy import copy

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.fit_recovery_affine import _partition, _Profile
from autoformalism.research.staged_fit_search import Search

# Never insert a zero in exp(pr). The positive floor only avoids log(0).
# Flag the entire near-zero differentiation step, not just an active bound.
RATE_FLOOR = 1e-12
NEAR_ZERO = 1e-6


def _blocks(e: Search) -> tuple[np.ndarray, np.ndarray]:
    """Condition on the feedback gain before certifying all remaining gains."""
    conditional = copy(e)
    conditional.free = e.free & np.array([k != "revisionGain0" for k in e.keys])
    blocks = _partition(conditional)
    if blocks is None or "pr" not in e.keys or not blocks[1][e.keys.index("pr")]:
        raise ValueError("Expected affine gains conditional on exp(pr) and feedback")
    gains, _ = blocks
    return gains, e.free & ~gains


def profile(e: Search, params: dict, *, budget: int) -> dict:
    """Fit the original pooled objective using a physical decay coordinate."""
    if type(budget) is not int or budget < 1 or set(params) != set(e.keys):
        raise ValueError("Expected declared parameters and a positive integer budget")
    x = e.vector(params)
    if not np.isfinite(x).all() or np.any(x[~e.free] != e.start[~e.free]):
        raise ValueError("Invalid or changed fixed parameters")
    gains, outer = _blocks(e)
    model = _Profile(e, x, gains, outer, budget)
    idx = e.keys.index("pr")
    j = list(np.flatnonzero(outer)).index(idx)
    direct = x[outer]
    direct[j] = max(RATE_FLOOR, np.exp(direct[j]))
    lower = np.full_like(direct, -np.inf)
    lower[j] = RATE_FLOOR

    def decode(point: np.ndarray) -> np.ndarray:
        original = point.copy()
        original[j] = np.log(point[j])
        return original

    def derivative(point: np.ndarray) -> np.ndarray:
        """Difference refitted gains in physical coordinates, respecting the floor."""
        if tuple(decode(point)) not in model.points:
            raise ArithmeticError("Unresolved profile")
        columns = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for i, step in enumerate(np.diag(np.maximum(1.0, abs(point)) * 1e-6)):
                left, right = np.maximum(lower, point - step), point + step
                _, plus = model.project(decode(right))
                _, minus = model.project(decode(left))
                columns.append((plus - minus) / (right[i] - left[i]))
        return np.column_stack(columns)

    success = False
    terminal = optimality = None
    diagnostics = {}
    try:
        model.qualify(x)
        fit = least_squares(
            lambda z: model.residual(decode(z)),
            direct,
            bounds=(lower, np.inf),
            jac=derivative,
            max_nfev=budget + 1,
            ftol=1e-12,
            xtol=1e-11,
            gtol=1e-10,
        )
        terminal, diagnostics = model.points[tuple(decode(fit.x))]
        optimality = float(fit.optimality) if np.isfinite(fit.optimality) else None
        if not diagnostics["eligible"]:
            stop = "unqualified_terminal"
        elif fit.x[j] <= NEAR_ZERO:
            stop = "rate_boundary"
        else:
            stop = str(fit.message)
            success = bool(fit.success)
    except TimeoutError:
        stop = "budget"
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
        model.failures += 1
        stop = "numerical_failure"

    def pack(point):
        return None if point is None else dict(zip(e.keys, point.tolist(), strict=True))

    def rate(point):
        return None if point is None else float(np.exp(point[idx]))

    return {
        "parameters": pack(model.best),
        "objective": model.loss,
        "terminal": pack(terminal),
        "terminal_matches": bool(success and np.array_equal(model.best, terminal)),
        "success": success,
        "stop": stop,
        "calls": model.calls,
        "jacobians": model.jacobians,
        "failures": model.failures,
        "progress": {
            "initial_objective": model.initial,
            "best_call": model.best_call,
            "fine_objective": model.fine_loss,
            "best_grid_gap": model.gap,
            "backoff_probes": model.backoffs,
            "feasible_evaluations": model.qualified,
            "resolution_or_domain_rejections": model.rejected,
            "fine_replays_in_calls": model.replays,
            "terminal_objective": diagnostics.get("objective"),
            "terminal_check": diagnostics,
            "optimality": optimality,
            "outer": [e.keys[i] for i in np.flatnonzero(outer)],
            "rate_floor": RATE_FLOOR,
            "near_zero": NEAR_ZERO,
            "best_rate": rate(model.best),
            "terminal_rate": rate(terminal),
            "boundary": model.best is not None and rate(model.best) <= NEAR_ZERO,
        },
    }
