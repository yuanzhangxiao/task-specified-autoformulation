"""Constrain previously successful terminal levels and late changes at fixed ODE rates.

The existing whole-event loss, immediate/delayed product, affine terms and shared
initialization stay identical. A protected sampled level or difference is an
affine functional of the remaining coefficients. Each feature therefore adds two
linear inequalities. Verification uses the original trajectory-shape measurement.
"""

from __future__ import annotations

from fractions import Fraction
from math import fsum

import numpy as np

from autoformalism.research import quiet_memory_fit as quiet
from autoformalism.research import witness_memory_product as product
from autoformalism.research.trajectory_shape_revision import measure_shape
from autoformalism.research.witness_quadratic_fit import Problem

FEATURES = ("terminal_level", "late_change")


def _observed(problem: Problem, key: str) -> dict:
    """Read applicability, tolerance and window from the registered shape metric."""
    e = problem.events[key]
    score = measure_shape(e.time, e.target, e.target, problem.scale)
    witnesses = score["witnesses"]
    return {
        feature: {
            "event": key,
            "feature": feature,
            "observed": float(e.target[-1])
            if feature == "terminal_level"
            else witnesses["observed_late_change"],
            "tolerance": witnesses["level_tolerance"],
            "tail_start": None
            if feature == "terminal_level"
            else witnesses["tail_start"],
        }
        for feature in FEATURES
        if score["features"][feature] is not None
    }


def endpoint_constraints(problem: Problem, parent_panel: dict) -> list[dict]:
    """Protect the incumbent's passing endpoints on its complete fitting panel."""
    panel = parent_panel["events"]
    if set(panel) != set(problem.events) or any(
        not k.startswith("train_") for k in panel
    ):
        raise ValueError("Expected exactly the parent's fitting events")
    constraints = []
    for key in sorted(panel):
        score = panel[key]
        if "error" in score:
            continue
        available = _observed(problem, key)
        for feature in FEATURES:
            passed = score["features"][feature]
            if (passed is not None and type(passed) is not bool) or (
                (feature in available) != (passed is not None)
            ):
                raise ValueError("Endpoint applicability differs from fitting data")
            if passed:
                constraints.append(available[feature])
    return constraints


def _validate(problem, endpoints):
    grouped = {}
    for req in endpoints:
        k, f = req["event"], req["feature"]
        if k not in problem.events or not k.startswith("train_") or f not in FEATURES:
            raise ValueError("Invalid protected fitting event or endpoint name")
        if k not in grouped:
            grouped[k] = _observed(problem, k)
        # Removing a consumed row also detects duplicated requirements.
        if grouped[k].pop(f, None) != req:
            raise ValueError("Protected endpoint differs from the fitting observation")


def audit_endpoints(problem: Problem, endpoints, forecasts: dict) -> dict:
    """Evaluate original shape checks, including their exact boundary convention."""
    scores, rows = {}, []
    for req in endpoints:
        key, feature = req["event"], req["feature"]
        if key not in scores:
            e = problem.events[key]
            scores[key] = measure_shape(e.time, e.target, forecasts[key], problem.scale)
        score = scores[key]
        predicted = (
            float(forecasts[key][-1])
            if feature == "terminal_level"
            else score["witnesses"]["predicted_late_change"]
        )
        rows.append(
            req
            | {
                "predicted": predicted,
                "absolute_error": abs(predicted - req["observed"]),
                "passed": score["features"][feature] is True,
            }
        )
    return {
        "applicable": bool(rows),
        "passed": all(r["passed"] for r in rows),
        "rows": rows,
    }


def _functional(t, values, start):
    """Apply a terminal level or an interpolated late change to a curve or matrix."""
    if start is None:
        return values[-1]
    if values.ndim == 1:
        return values[-1] - np.interp(start, t, values)
    return values[-1] - np.asarray([np.interp(start, t, col) for col in values.T])


def _endpoint_rows(problem, endpoints, design, offset):
    """Represent |observed - (fixed + row @ coefficients)| <= tolerance."""
    rows, rhs = [], []
    for req in endpoints:
        k, start = req["event"], req["tail_start"]
        t = problem.events[k].time
        row = _functional(t, design[k], start)
        delta = req["observed"] - _functional(t, offset[k], start)
        rows.extend((row, -row))
        rhs.extend((delta - req["tolerance"], -delta - req["tolerance"]))
    return rows, rhs


def _design(problem, feedback, decay, term):
    """Tabulate the affine, memory and product responses at the fixed rates."""
    model, matrix = problem.model, problem.matrix
    names = model["names"]
    base, basis = product.profile._coordinates(matrix, problem.original, feedback)
    coeff, directions = matrix @ base, matrix @ basis
    coeff[1], directions[1, :] = feedback, feedback
    design, offset, weighted, residual = {}, {}, [], []
    driver = names.index(model["drivers"][0])
    for k, e in problem.events.items():
        t, x = e.time, e.signals
        offset[k] = product.family.scalar._rollout(t, x, e.target[0], coeff)
        columns = [
            product.family.scalar._rollout(t, x, 0.0, direction)
            for direction in directions.T
        ]
        u = x[:, [driver]] - model["input_centers"][0]
        memory = product.family.lag._design(t, u, [0], [-feedback, decay])[:, -2:]
        design[k] = np.column_stack(
            (*columns, memory, product._columns(t, x, names, term, feedback, decay))
        )
        weight = 1 / (problem.scale * np.sqrt(len(t) * len(problem.events)))
        weighted.append(weight * design[k])
        residual.append(weight * (offset[k] - e.target))
    return base, basis, design, offset, np.vstack(weighted), np.concatenate(residual)


def _rows(problem, endpoints, design, offset, bounds, canceled, term, feedback, decay):
    """Retain all inherited turn and signed-extremum rows along with the endpoints."""
    rows, rhs = _endpoint_rows(problem, endpoints, design, offset)
    for turn in problem.turns:
        k, i, j, s = turn["event"], turn["first"], turn["last"], turn["sign"]
        rows.append(s * (design[k][j] - design[k][i]))
        rhs.append(turn["minimum_change"] - s * (offset[k][j] - offset[k][i]))
    for bound, cancels in zip(bounds, canceled, strict=True):
        i, sign = bound["index"], bound["sign"]
        w = {k: sign * float(Fraction(v)) for k, v in bound["weights"].items()}
        row = sum(weight * design[k][i] for k, weight in w.items())
        fixed = fsum(weight * offset[k][i] for k, weight in w.items())
        if cancels:
            row[:-2], fixed = 0.0, 0.0
        row[-2:] = sign * product._weighted_columns(
            problem.events, problem.model["names"], term, bound, feedback, decay
        )
        rows.append(row)
        rhs.append(bound["minimum_change"] - fixed)
    return np.vstack(rows), np.asarray(rhs)


def _fit(problem, feedback, decay, term, endpoints, bounds, canceled):
    base, basis, design, offset, a, b = _design(problem, feedback, decay, term)
    rows, rhs = _rows(
        problem, endpoints, design, offset, bounds, canceled, term, feedback, decay
    )
    n = a.shape[1]
    names = problem.model["names"]

    def solve(obj, ineq, minimum, pad, details):
        inf = np.full(obj.shape[1], np.inf)
        z, _, cert = product.profile.constrained_least_squares(
            obj, b, -inf, inf, ineq, -minimum - pad, np.finfo(float).max
        )
        x = z[:n]
        status = "conditional_optimum" if pad == 0 else "interior_replay"
        theta = base + basis @ x[:-4]
        model = problem.model | {
            "terms": [
                t | {"coefficient": float(v)}
                for t, v in zip(problem.model["terms"], theta, strict=True)
            ],
            "gain": float(x[-4]),
            "latent_initial": float(x[-3]),
            "decay": decay,
            "quadratic": term | {"coefficient": float(x[-2])},
            "quadratic_memory": term | {"coefficient": float(x[-1])},
            "optimizer_status": status,
        }
        curves, losses = {}, []
        for k, e in problem.events.items():
            u = dict(zip(names, e.signals.T, strict=True))
            curves[k] = pred = product.forecast(model, e.time, e.target[0], u)
            tol = 2e-9 * max(1.0, problem.scale, float(np.max(abs(pred))))
            if not np.allclose(pred, offset[k] + design[k] @ x, rtol=0, atol=tol):
                raise ArithmeticError(
                    "Linear endpoint design disagrees with ODE replay"
                )
            losses.append(np.mean(((pred - e.target) / problem.scale) ** 2))
        model["train_nmse"] = loss = float(np.mean(losses))
        if not np.isfinite(loss):
            raise ArithmeticError("Nonfinite original-equation fitting loss")
        turn = product.audit_turns(problem.turns, curves)
        contrast = product._contrast_audit(bounds, curves)
        endpoint = audit_endpoints(problem, endpoints, curves)
        ok = (
            (not problem.turns or turn["passed"])
            and contrast["passed"]
            and endpoint["passed"]
        )
        receipt = {
            k: cert[k]
            for k in (
                "normalized_kkt_residual",
                "complementarity_residual",
                "kkt_tolerance",
                "primal_tolerance",
                "cutting_plane_solves",
                "iterations",
                "design_rank",
                "constraints",
            )
        }
        return {
            "status": status,
            "model": model,
            "train_nmse": loss,
            "certificate": receipt | details | {"safety_pad": pad},
            "quiet_audit": quiet.audit_quiet(problem.quiet, curves),
            "contrast_audit": contrast,
            "endpoint_audit": endpoint,
            "turn_audit": turn,
            "audit": {"passed": ok},
        }, x

    obj, joint, limits = quiet._joint_design(
        a, rows, rhs, design, offset, problem.quiet
    )
    phase = None
    reason = "primary_feasibility_unresolved"
    try:
        phase = product.profile._phase_one(joint, limits, obj)
        if phase == 2:
            return {"status": "conditional_lp_infeasible", "lp_status": 2}
        if phase == 0:
            reason = "original_forecast_margin_failure"
            for pad in (0.0, 1e-9 * problem.scale):
                result, _ = solve(
                    obj,
                    joint,
                    limits,
                    pad,
                    {"constraint_form": "auxiliary_lower_levels"},
                )
                if result["audit"]["passed"] and result["quiet_audit"]["passed"]:
                    result["audit"] = result.pop("turn_audit")
                    return result
    except product.profile.NUMERIC_ERRORS as exc:
        reason = str(exc)
    result = quiet._bounded_separation(
        a, rows, rhs, problem.quiet, design, offset, problem.scale, solve
    )
    if "turn_audit" in result:
        result["audit"] = result.pop("turn_audit")
    if phase == 0 and result["status"] == "conditional_lp_infeasible":
        result = {"status": "unresolved", "reason": "inconsistent_full_and_relaxed_lp"}
    return result | {"primary_status": "unresolved", "primary_reason": reason}


def fit_cell(
    problem: Problem,
    feedback: float,
    decay: float,
    term,
    *,
    contrast_bounds=(),
    endpoints=(),
) -> dict:
    """Fit the same two-path product at fixed rates under the optional shape bounds."""
    if not endpoints:
        result = product.fit_cell(
            problem,
            feedback,
            decay,
            term,
            route="both",
            contrast_bounds=contrast_bounds,
        )
        if "model" in result:
            result["endpoint_audit"] = audit_endpoints(problem, (), {})
        return result
    if (
        problem.model["kind"] != "lag"
        or term is None
        or not np.isfinite([feedback, decay]).all()
        or decay <= 0
    ):
        raise ValueError(
            "Require a two-path product, one lag and finite rates with positive decay"
        )
    _validate(problem, endpoints)
    spec = product.direct._pair_spec(problem, term)
    bounds = tuple(contrast_bounds)
    canceled = product._validate_bounds(problem, bounds)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = _fit(
                problem,
                float(feedback),
                float(decay),
                spec,
                endpoints,
                bounds,
                canceled,
            )
    except product.profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return result | {"feedback": float(feedback), "decay": float(decay)}
