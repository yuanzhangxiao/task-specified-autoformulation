"""Profile affine forecast coefficients subject to observed rise/fall inequalities.

Fixing the coefficient of y in y' and the decay of the hidden state makes the
whole-event forecast affine in all remaining parameters, including the common
hidden initial. The two arms use identical profile cells and training losses.
"""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
from scipy.optimize import linprog

from autoformalism.fitting.concentration_profile import constrained_least_squares
from autoformalism.research import local_scalar_extension as family
from autoformalism.research.memory_turn_constraints import audit_turns

RATE_POINTS = 5
NUMERIC_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def _coordinates(matrix: np.ndarray, original: np.ndarray, feedback: float) -> tuple:
    """Eliminate one fitted coefficient to impose the exact target feedback."""
    loading = matrix[1]
    pivots = np.flatnonzero(loading)
    base = original.copy()
    basis = np.eye(len(base))
    if not pivots.size:
        if feedback != 0:
            raise ValueError("Nonzero feedback outside the declared scalar support")
        return base, basis
    pivot = int(pivots[0])
    free = np.arange(len(base)) != pivot
    base[pivot] = (feedback - loading[free] @ base[free]) / loading[pivot]
    basis = basis[:, free]
    basis[pivot, :] = -loading[free] / loading[pivot]
    return base, basis


def _problem(model: dict, rows: list[dict], constraints: list[dict]) -> tuple:
    """Check shared inputs, fitting-only witnesses and the archived model."""
    names, target = model["names"], model["target"]
    if (
        model["kind"] != "lag"
        or len(model["drivers"]) != 1
        or not rows
        or not constraints
        or list(names) != sorted(set(names))
    ):
        raise ValueError(
            "Require a fitted single lag, training rows and turn witnesses"
        )
    driver = family._driver_indices("lag", tuple(model["drivers"]), names)[0]
    matrix, original = family._structure(model, names)
    events = family.scalar._events(rows, target, names)
    by_id = dict(zip(sorted(r["id"] for r in rows), events, strict=True))
    truth = {k: event.target for k, event in by_id.items()}
    if not audit_turns(constraints, truth)["passed"]:
        raise ValueError("Turn inequalities must agree with the fitting observations")
    for c in constraints:
        pair = truth[c["event"]][[c["first"], c["last"]]]
        if not np.array_equal(pair, c["observed_values"]):
            raise ValueError("Turn endpoints differ from fitting measurements")
    if not np.isfinite([model["decay"], model["gain"], model["latent_initial"]]).all():
        raise ValueError("Expected finite lag parameters")
    center = float(np.mean(np.concatenate([e.signals[:, driver] for e in events])))
    if model["input_centers"] != [center] or model["decay"] <= 0:
        raise ValueError(
            "Archived lag requires fitting-only centering and positive decay"
        )
    scale = float(np.std(np.concatenate([e.target for e in events])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Need finite positive fitting target variance")
    return matrix, original, by_id, driver, scale


def _rate_grid(model, events, matrix, original, points):
    span = max(e.time[-1] - e.time[0] for e in events.values())
    dt = np.median(np.concatenate([np.diff(e.time) for e in events.values()]))
    positive = np.geomspace(0.05 / span, 10 / dt, points).tolist()
    prior_a = float(matrix[1] @ original)
    feedback = {prior_a}
    if matrix[1].any():
        feedback.update([0.0, 1.0 / span, *(-v for v in positive)])
    return sorted(feedback), sorted({float(model["decay"]), *positive})


def _design(
    model: dict,
    events: dict,
    driver: int,
    matrix,
    original,
    a,
    decay,
    constraints,
    scale,
) -> tuple:
    """Build equal-event residuals and signed unweighted forecast differences."""
    base, basis = _coordinates(matrix, original, a)
    fixed = matrix @ base
    fixed[1] = a
    parameters = matrix @ basis
    parameters[1, :] = a
    design, offset = {}, {}
    weighted, residual = [], []
    for key, e in events.items():
        y0, t, inputs = e.target[0], e.time, e.signals
        offset[key] = family.scalar._rollout(t, inputs, y0, fixed)
        columns = [family.scalar._rollout(t, inputs, 0.0, col) for col in parameters.T]
        driven = inputs[:, [driver]] - model["input_centers"][0]
        memory = family.lag._design(t, driven, [0], [-a, decay])
        design[key] = np.column_stack([*columns, memory[:, -2:]])
        weight = 1 / (scale * np.sqrt(len(t) * len(events)))
        weighted.append(weight * design[key])
        residual.append(weight * (offset[key] - e.target))

    signed, required = [], []
    for c in constraints:
        e, i, j, s = c["event"], c["first"], c["last"], c["sign"]
        signed.append(s * (design[e][j] - design[e][i]))
        required.append(c["minimum_change"] - s * (offset[e][j] - offset[e][i]))
    return (
        base,
        basis,
        design,
        offset,
        np.vstack(weighted),
        np.concatenate(residual),
        np.vstack(signed),
        np.asarray(required),
    )


def _validate_endpoint(
    model,
    events,
    constraints,
    scale,
    feedback,
    decay,
    coefficients,
    gain,
    initial,
    design,
    offset,
    linear,
    status,
    certificate,
):
    """Replay the original equations at the fitted vector and check every row."""
    fitted = {
        **model,
        "terms": [
            {**t, "coefficient": float(c)}
            for t, c in zip(model["terms"], coefficients, strict=True)
        ],
        "gain": float(gain),
        "latent_initial": float(initial),
        "decay": decay,
        "optimizer_status": status,
        "optimizer_nfev": None,
    }
    forecasts, losses = {}, []
    for key, e in events.items():
        supplied = dict(zip(model["names"], e.signals.T, strict=True))
        curve = family.forecast(fitted, e.time, e.target[0], supplied)
        predicted = offset[key] + design[key] @ linear
        tolerance = 2e-9 * max(1.0, scale, float(np.max(np.abs(curve))))
        if not np.allclose(predicted, curve, rtol=0.0, atol=tolerance):
            raise ValueError("Conditional design disagrees with original rollout")
        losses.append(float(np.mean(((curve - e.target) / scale) ** 2)))
        forecasts[key] = curve
    loss = float(np.mean(losses))
    if not np.isfinite(loss):
        raise ValueError("Nonfinite replayed fitting loss")
    fitted["train_nmse"] = loss
    return {
        "status": status,
        "model": fitted,
        "feedback": feedback,
        "decay": decay,
        "train_nmse": loss,
        "audit": audit_turns(constraints, forecasts),
        "certificate": certificate,
    }


def _unconstrained(a, b):
    units = np.linalg.norm(a, axis=0)
    units[units == 0] = 1.0
    h = a / units
    v, _, rank, _ = np.linalg.lstsq(h, -b, rcond=None)
    residual = h @ v + b
    stationarity = float(np.max(np.abs(h.T @ residual)))
    tolerance = 2e-7 * max(1.0, float(np.linalg.norm(residual)))
    if stationarity > tolerance:
        raise ValueError("Unconstrained least-squares stationarity unresolved")
    return v / units, {
        "stationarity": stationarity,
        "tolerance": tolerance,
        "rank": int(rank),
    }


def _phase_one(c, rhs, a):
    """Return the LP status at these two rates, using the same free coordinates."""
    units = np.linalg.norm(a, axis=0)
    normalized = c / np.where(units > 0, units, 1.0)
    rows = np.maximum(np.linalg.norm(normalized, axis=1), 1e-12)
    solution = linprog(
        np.zeros(a.shape[1]),
        A_ub=-normalized / rows[:, None],
        b_ub=-rhs / rows,
        bounds=(None, None),
        method="highs",
    )
    return int(solution.status)


def _fit_cell(
    model, events, constraints, driver, matrix, original, scale, feedback, decay
):
    base, basis, design, offset, a, b, c, rhs = _design(
        model, events, driver, matrix, original, feedback, decay, constraints, scale
    )

    def replay(linear, status, audit):
        return _validate_endpoint(
            model,
            events,
            constraints,
            scale,
            feedback,
            decay,
            base + basis @ linear[:-2],
            linear[-2],
            linear[-1],
            design,
            offset,
            linear,
            status,
            audit,
        )

    unconstrained = None
    try:
        coefficients, audit = _unconstrained(a, b)
        unconstrained = replay(coefficients, "unconstrained_optimum", audit)
    except NUMERIC_ERRORS as exc:
        plain = {"status": "unresolved", "reason": str(exc)}
    else:
        plain = unconstrained
    if unconstrained and unconstrained["audit"]["passed"]:
        return plain, unconstrained | {"status": "unconstrained_optimum_feasible"}

    try:
        feasibility = _phase_one(c, rhs, a)
        if feasibility == 2:
            return plain, {
                "status": "conditional_lp_infeasible",
                "lp_status": feasibility,
            }
        lower = np.full(a.shape[1], -np.inf)
        pads = (0.0, 1e-9 * scale)
        for pad in pads:
            linear, _, audit = constrained_least_squares(
                a, b, lower, -lower, c, -rhs - pad, np.finfo(float).max
            )
            receipt = {
                k: audit[k]
                for k in (
                    "normalized_kkt_residual",
                    "complementarity_residual",
                    "kkt_tolerance",
                    "primal_tolerance",
                    "cutting_plane_solves",
                    "iterations",
                    "design_rank",
                )
            }
            fitted = replay(
                linear,
                "conditional_optimum" if pad == 0 else "interior_replay",
                receipt | {"safety_pad": float(pad), "lp_status": feasibility},
            )
            if fitted["audit"]["passed"]:
                return plain, fitted
        return plain, {
            "status": "unresolved",
            "reason": "original_forecast_margin_failure",
        }
    except NUMERIC_ERRORS as exc:
        return plain, {"status": "unresolved", "reason": str(exc)}


def profile_memory(
    model: dict,
    fitting: list[dict],
    constraints: list[dict],
    *,
    rate_points: int = RATE_POINTS,
) -> dict:
    """Fit matched constrained and unconstrained profiles over an explicit rate grid.

    A cell is convex after holding scalar feedback and lag decay fixed. Each
    shared coefficient remains unrestricted within its original tied support.
    Conditional guarantees refer to the sampled pairs and numerical tolerance.
    LP infeasibility on the floating design is reported only for that cell.
    Winner selection uses mean fitting-event NMSE under each arm's objective.
    """
    if type(rate_points) is not int or rate_points < 2:
        raise ValueError("Require at least two positive geometric grid points")
    matrix, original, events, driver, scale = _problem(model, fitting, constraints)
    feedback, decay = _rate_grid(model, events, matrix, original, rate_points)
    arms = ("unconstrained", "constrained")
    winners = dict.fromkeys(arms)
    profiles = []
    counts = {arm: Counter() for arm in arms}
    for a, pole in product(feedback, decay):
        row = {"feedback": a, "decay": pole}
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                plain, restricted = _fit_cell(
                    model, events, constraints, driver, matrix, original, scale, a, pole
                )
        except NUMERIC_ERRORS as exc:
            plain = restricted = {"status": "unresolved", "reason": str(exc)}
        for arm, endpoint in zip(arms, (plain, restricted), strict=True):
            brief = {k: v for k, v in endpoint.items() if k not in ("model", "audit")}
            if "model" in endpoint:
                brief["turns_passed"] = endpoint["audit"]["passed"]
                brief["maximum_shortfall"] = endpoint["audit"]["maximum_shortfall"]
                best = winners[arm]
                if best is None or endpoint["train_nmse"] < best["train_nmse"]:
                    winners[arm] = endpoint
            row[arm] = brief
            counts[arm][endpoint["status"]] += 1
        profiles.append(row)
    return {
        "rate_pairs": len(profiles),
        "profiles": profiles,
        "winners": winners,
        "status_counts": {k: dict(v) for k, v in counts.items()},
        "policy": {
            "rate_points": rate_points,
            "feedback_grid": feedback,
            "decay_grid": decay,
            "common_shared_initial": True,
            "scope": "conditional binary64 profiles on the finite rate grid",
        },
    }
