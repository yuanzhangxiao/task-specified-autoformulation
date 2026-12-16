"""Local information at a saved training fit, independent of optimizer stopping."""

from __future__ import annotations

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.confidence_checks import sensitivity
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.staged_fit_search import Search, weights

_STEP = 1e-5
_FLOOR = 1e-8
_RTOL = 0.01


class _SampledDomain(ArithmeticError):
    """A probe trajectory leaves a required sampled domain."""


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def _columns(
    engine: Search, x: np.ndarray, units: np.ndarray, result: dict
) -> list[np.ndarray]:
    """Compare two displacements and two RK4 resolutions in scaled coordinates."""
    _, steps = solver.replay_grid(engine.substeps)
    fine = solver._Rollout(engine.graph, engine.formula, engine.names, steps)
    records = [fine.record(row) for row in engine.rows]
    # Give every trajectory equal mass before any fitting-specific emphasis.
    scale = weights(engine.rows, engine.names, [], []) / engine.scale[:, None]

    def predict(z: np.ndarray, refined: bool) -> np.ndarray:
        result["calls"] += 1
        model, data = (fine, records) if refined else (engine.model, engine.records)
        values = model.run(data, z)
        if not engine._admissible(values):
            raise _SampledDomain
        return np.concatenate([y for y, _ in values], axis=1)

    base = predict(x, False)
    ref = predict(x, True)
    gap = float(np.max(abs(base - ref) / engine.scale[:, None]))
    result["grid_gap"] = gap
    if gap > 0.01:
        result["reasons"].append("grid_disagreement")
        return []

    columns = []
    for i in np.flatnonzero(engine.free):
        key = engine.keys[i]
        delta = np.zeros_like(x)
        delta[i] = units[i] * _STEP
        coarse = (
            (predict(x + delta, False) - predict(x - delta, False))
            * scale
            / (2 * _STEP)
        )
        slopes, asymmetry = [], []
        for divisor in (1, 2):
            step = delta / divisor
            right = (predict(x + step, True) - ref) * scale / (_STEP / divisor)
            left = (ref - predict(x - step, True)) * scale / (_STEP / divisor)
            slopes.append((right + left) / 2)
            asymmetry.append(_rms(right - left))
        column = slopes[-1]
        error = {
            "one_sided_gap": max(asymmetry),
            "step_gap": _rms(slopes[0] - column),
            "grid_gap": _rms(coarse - slopes[0]),
        }
        result["agreement"][key] = error
        if max(error.values()) > _FLOOR + _RTOL * _rms(column):
            result["reasons"].append(f"unstable_derivative:{key}")
        columns.append(column)
    return columns


def _summarize(
    engine: Search,
    columns: list[np.ndarray],
    names: tuple[str, ...],
    units: np.ndarray,
    result: dict,
) -> None:
    """Resolve joint weaknesses including compensation with fitted initializers."""
    matrix = np.column_stack([column.ravel() for column in columns])
    report = sensitivity(matrix / units, units, names)
    # A reduced SVD omits null directions when the Jacobian is wide.
    if matrix.shape[0] < matrix.shape[1]:
        report["condition_number"] = report["weak_direction"] = None
    result["sensitivity"] = report
    # A singular value below the observed change in the Jacobian between
    # numerical settings is insufficient evidence of a resolved direction.
    resolution = float(
        np.sqrt(
            sum(
                (e["step_gap"] + e["grid_gap"]) ** 2
                for e in result["agreement"].values()
            )
        )
    )
    result["resolution"] = resolution
    if report["rank"] < len(names):
        result["reasons"].append("rank_deficient")
    elif report["singular_values"][-1] <= max(_FLOOR, resolution):
        result["reasons"].append("weak_direction_at_numerical_resolution")
    cuts = np.cumsum([len(r.time) for r in engine.rows])[:-1]
    for key, column in zip(names, columns, strict=True):
        energy = np.add.reduceat((column**2).sum(axis=0), np.r_[0, cuts])
        if _rms(column) > _FLOOR and energy.max() >= 0.9 * energy.sum():
            j = int(np.argmax(energy))
            result["concentrated"][key] = {
                "event": engine.rows[j].trajectory_id,
                "fraction": float(energy[j] / energy.sum()),
            }
    result["status"] = "weak" if result["reasons"] else "locally_constrained"


def assess(engine: Search, parameters: dict) -> dict:
    """Screen one checkpoint in at most 2 + 6 * n_free training-panel rollouts.

    Status describes local numerical distinguishability only. It does not establish
    convergence, statistical uncertainty, global uniqueness or scientific validity.
    """
    if set(parameters) != set(engine.keys):
        raise ValueError("Expected complete checkpoint parameters")
    x = engine.vector(parameters)
    if not np.isfinite(x).all() or np.any(
        x[~engine.free] != engine.start[~engine.free]
    ):
        raise ValueError("Invalid or changed fixed checkpoint parameters")
    names = tuple(engine.keys[i] for i in np.flatnonzero(engine.free))
    parser = RestrictedParser()
    initials = set()
    for state, text in engine.formula["initializers"].items():
        initials.update(parser.parse(text, location=state).symbols)
    result = {
        "status": "unresolved" if names else "fixed",
        "calls": 0,
        "reasons": [],
        "initializer_parameters": sorted(initials.intersection(names)),
        "agreement": {},
        "concentrated": {},
        "sensitivity": None,
    }
    if names:
        units = np.maximum(abs(x), engine.units)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                columns = _columns(engine, x, units, result)
                if not result["reasons"]:
                    _summarize(engine, columns, names, units[engine.free], result)
        except _SampledDomain:
            result["reasons"].append("sampled_domain")
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            result["reasons"].append("numerical_failure")
            result["sensitivity"] = None
    return result
