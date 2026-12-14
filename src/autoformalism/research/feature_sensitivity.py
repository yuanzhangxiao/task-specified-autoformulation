"""Local training diagnostics for a feature of any differentiable rollout.

All steps are in the caller's scaled coordinates. A direction requires an
independent constrained refit and nonlinear replay before use.
"""

from __future__ import annotations

import numpy as np

RADIUS = 0.1
RANK_RTOL = 1e-8
FLOOR = 1e-12


def _norm(x: np.ndarray) -> float:
    value = float(np.linalg.norm(x))
    if not np.isfinite(value):
        raise ArithmeticError("Unresolved norm")
    return value


def _step(matrix: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Minimum-norm linearized repair within a Euclidean trust region."""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    keep = s > max(FLOOR, RANK_RTOL * s[0])
    gradient = s[keep] * (u[:, keep].T @ error)
    curvature = s[keep] ** 2

    def solve(damping: float) -> np.ndarray:
        return -vt[keep].T @ (gradient / (curvature + damping))

    step = solve(0)
    if _norm(step) <= RADIUS:
        return step
    # The norm decreases monotonically and is at most ||gradient|| / damping.
    lo, hi = 0.0, _norm(gradient) / RADIUS
    for _ in range(80):
        mid = (lo + hi) / 2
        if _norm(solve(mid)) > RADIUS:
            lo = mid
        else:
            hi = mid
    return solve(hi)


def _screen(names: list[str], j: np.ndarray, f: np.ndarray, error: np.ndarray) -> dict:
    """Compress the tall observation matrix while preserving column geometry."""
    _, singular, vt = np.linalg.svd(j, full_matrices=False)
    cutoff = max(RANK_RTOL * singular[0], FLOOR)
    reduced = singular[:, None] * vt
    columns = {}
    for i, name in enumerate(names):
        target = reduced[:, i]
        others = np.delete(reduced, i, axis=1)
        basis, values, _ = np.linalg.svd(others, full_matrices=False)
        nuisance = basis[:, values > cutoff]
        unique = target - nuisance @ (nuisance.T @ target)
        columns[name] = {
            "prediction_rms": _norm(target),
            "after_nuisance_rms": _norm(unique),
            "nuisance_rank": nuisance.shape[1],
            "feature_rms": _norm(f[:, i]),
        }

    tradeoffs = {}
    for key, weight in (("feature_only", 0.0), ("preserve_predictions", 1.0)):
        # Compare feature MSE alone against feature MSE + prediction change MSE.
        matrix = np.vstack((f, weight * reduced))
        step = _step(matrix, np.r_[error, np.zeros(len(reduced))])
        tradeoffs[key] = {
            "direction": dict(zip(names, step.tolist(), strict=True)),
            "step_norm": _norm(step),
            "feature_rms_after": _norm(error + f @ step),
            "prediction_change_rms": _norm(reduced @ step),
        }
    return {
        "singular_values": singular.tolist(),
        "rank": int(np.count_nonzero(singular > cutoff)),
        "rank_cutoff": float(cutoff),
        "columns": columns,
        "feature_rms": _norm(error),
        "tradeoffs": tradeoffs,
    }


def diagnose(
    names: list[str],
    jacobian: np.ndarray,
    feature_jacobian: np.ndarray,
    feature_error: np.ndarray,
    *,
    unreliable: list[str],
    at_bounds: list[str],
) -> dict:
    """Screen joint changes using prediction minus observation in training SD.

    J and F contain one row per normalized reading and feature respectively.
    Freeze flagged coordinates throughout, including nuisance projections.
    Rank refers only to the remaining columns at this point and threshold.
    No parameter accuracy, feasibility or global identifiability is certified.
    """
    j, f, error = (
        np.asarray(x, float) for x in (jacobian, feature_jacobian, feature_error)
    )
    if (
        any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
        or (set(unreliable) | set(at_bounds)) - set(names)
        or j.ndim != 2
        or f.ndim != 2
        or min(len(j), len(f)) == 0
        or j.shape[1] != len(names)
        or f.shape[1] != len(names)
        or error.shape != (len(f),)
    ):
        raise ValueError("Expected aligned, named prediction and feature derivatives")
    excluded = set(unreliable) | set(at_bounds)
    indices = [i for i, name in enumerate(names) if name not in excluded]
    active = [names[i] for i in indices]
    result = {
        "active": active,
        "excluded": sorted(excluded),
        "at_bounds": sorted(set(at_bounds)),
        "unreliable": sorted(set(unreliable)),
        "radius": RADIUS,
        "requires_nonlinear_replay": True,
    }
    if not active:
        return result | {"status": "no_free_directions"}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = np.sqrt(len(f))
            data = (
                j[:, indices] / np.sqrt(len(j)),
                f[:, indices] / scale,
                error / scale,
            )
            if not all(np.isfinite(x).all() for x in data):
                return result | {"status": "unresolved"}
            diagnostics = _screen(active, *data)
    except (ArithmeticError, np.linalg.LinAlgError):
        return result | {"status": "unresolved"}
    result["status"] = "restricted_screen" if excluded else "local_screen"
    return result | diagnostics
