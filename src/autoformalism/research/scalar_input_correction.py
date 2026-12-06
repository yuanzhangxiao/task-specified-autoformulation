"""Keep a scalar affine ODE fixed and fit an immediate and delayed input product.

With P=(u_i-c_i)(u_j-c_j), the revised ODE is y'=f(y,u)+aP+z and
z'=-d*z+bP, z(0)=0. For fixed d>0 its forecast is linear in (a,b).
Whenever P vanishes throughout an event the scalar forecast is preserved for
every a,b,d, every observed initial target and every input sampling grid.
"""

from __future__ import annotations

import numpy as np

from autoformalism.research import witness_memory_product as product
from autoformalism.research import witness_range_fit as protected
from autoformalism.research.witness_quadratic_fit import Problem


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Roll out the scalar ODE plus its causal product correction in physical units."""
    c = model["correction"]
    names = model["names"]
    if (
        model.get("kind") != "scalar"
        or names != sorted(supplied)
        or not np.isfinite(initial)
        or len(c["inputs"]) != 2
        or len(c["centers"]) != 2
        or not set(c["inputs"]) <= set(names)
        or not np.isfinite(
            [c["direct_gain"], c["memory_gain"], c["decay"], *c["centers"]]
        ).all()
        or c["decay"] <= 0
    ):
        raise ValueError("Invalid scalar product correction or supplied inputs")
    scalar = product.family.scalar
    t = scalar._time(time)
    x = scalar._signals(supplied, names, t)
    matrix, original = product.family._structure(model, names)
    coeff = matrix @ original
    parent = scalar._rollout(t, x, initial, coeff)
    columns = product._columns(t, x, names, c, coeff[1], c["decay"])
    result = parent + columns @ [c["direct_gain"], c["memory_gain"]]
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite corrected forecast")
    return result


def _design(problem, term, decay):
    """Calculate the fixed parent forecast and two exact convolution columns."""
    coeff = problem.matrix @ problem.original
    offset, columns, weighted, residuals = {}, {}, [], []
    for key, event in problem.events.items():
        weight = 1 / (problem.scale * np.sqrt(len(event.time) * len(problem.events)))
        x, t = event.signals, event.time
        offset[key] = product.family.scalar._rollout(t, x, event.target[0], coeff)
        columns[key] = product._columns(
            t, x, problem.model["names"], term, coeff[1], decay
        )
        weighted.append(weight * columns[key])
        residuals.append(weight * (offset[key] - event.target))
    return columns, offset, np.vstack(weighted), np.concatenate(residuals)


def _conflict(problem, endpoints, ranges, bounds, matrix, limits):
    """Attempt an exact row combination on outward-relaxed tabulated inequalities."""
    labels = [
        f"{r['event']}/{r['feature']}/{side}"
        for r in endpoints
        for side in ("low", "high")
    ]
    labels.extend(f"{r['event']}/turn/{r['first']}-{r['last']}" for r in problem.turns)
    labels.extend(f"contrast/{r['sign']}/{r['index']}" for r in bounds)
    for r in problem.quiet:
        for side in ("point_low", "point_high", "range_low", "range_high"):
            labels.extend(
                f"{r['event']}/quiet/{side}/{i}"
                for i in range(len(r["observed_values"]))
            )
    for r in ranges:
        for side in ("range_low", "range_high"):
            labels.extend(
                f"{r['event']}/{side}/{i}"
                for i in range(len(problem.events[r["event"]].time))
            )
    # Fit-turn and contrast replays tolerate tiny boundary residuals. Report
    # a witness only if a wider set still admits the exact dual contradiction.
    relaxation = 1e-8 * np.maximum(1.0, abs(limits))
    proof = protected.lp.certificate(-matrix, -limits + relaxation, labels)
    return proof if proof["status"] == "certified_infeasible" else None


def _fit(problem, decay, term, endpoints, ranges, bounds):
    columns, offset, objective, residual = _design(problem, term, decay)
    feedback = float(problem.matrix[1] @ problem.original)
    rows, rhs, _ = protected._base_rows(
        problem, endpoints, columns, offset, bounds, term, (feedback, decay)
    )
    # Quiet and range protections add free lower-envelope levels. Only the
    # first two coordinates enter the ODE and its whole-event objective.
    obj, matrix, limits = protected.ep.quiet._joint_design(
        objective, rows, rhs, columns, offset, problem.quiet
    )
    obj, matrix, limits = protected._extend(
        obj, matrix, limits, columns, offset, ranges
    )
    profile = product.profile
    if len(matrix):
        phase = profile._phase_one(matrix, limits, obj)
        if phase != 0:
            return {
                "status": "conditional_lp_infeasible" if phase == 2 else "unresolved",
                "lp_status": phase,
                "conflict": (
                    _conflict(problem, endpoints, ranges, bounds, matrix, limits)
                    if phase == 2
                    else None
                ),
            }
    inf = np.full(obj.shape[1], np.inf)
    reason = "forecast_at_numerical_boundary"
    for pad in (0.0, 1e-9 * problem.scale):
        try:
            sol, _, certificate = profile.constrained_least_squares(
                obj, residual, -inf, inf, matrix, -limits - pad, np.finfo(float).max
            )
        except profile.NUMERIC_ERRORS as exc:
            reason = str(exc)
            continue
        a, b = map(float, sol[:2])
        model = problem.model | {
            "correction": term | {"direct_gain": a, "memory_gain": b, "decay": decay}
        }
        curves = {}
        for k, e in problem.events.items():
            supplied = dict(zip(model["names"], e.signals.T, strict=True))
            y = forecast(model, e.time, e.target[0], supplied)
            atol = 2e-10 * max(1.0, problem.scale, float(np.max(abs(y))))
            if not np.allclose(y, offset[k] + columns[k] @ sol[:2], rtol=0, atol=atol):
                raise ArithmeticError("Saved forecast differs from the fitting design")
            curves[k] = y
        audits = protected._audit(problem, curves, endpoints, ranges, bounds)
        if protected._passed(audits):
            loss = protected._loss(problem, curves)
            return {
                "status": "conditional_optimum" if pad == 0 else "interior_replay",
                "train_nmse": loss,
                "model": model,
                "certificate": {
                    k: certificate[k]
                    for k in (
                        "normalized_kkt_residual",
                        "complementarity_residual",
                        "kkt_tolerance",
                        "primal_tolerance",
                        "design_rank",
                    )
                }
                | {"safety_pad": pad},
                **audits,
            }
    return {"status": "unresolved", "reason": reason}


def fit_cell(
    problem: Problem, decay: float, term, *, endpoints=(), ranges=(), contrast_bounds=()
) -> dict:
    """Fit two product gains at fixed parent coefficients and memory decay.

    The training rows, interpolation, scale and product centers come from the
    existing scalar preparation. Retain only a jointly feasible ODE replay.
    """
    if (
        problem.model["kind"] != "scalar"
        or not np.isfinite(decay)
        or decay <= 0
        or term is None
    ):
        raise ValueError("Expected a fixed scalar parent, positive decay and product")
    spec = product.direct._pair_spec(problem, term)
    protected._validate(problem, endpoints, ranges)
    bounds = tuple(contrast_bounds)
    product._validate_bounds(problem, bounds)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = _fit(problem, float(decay), spec, endpoints, ranges, bounds)
    except product.profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return result | {"decay": float(decay)}
