"""Fit one memory equation with observed turns and protected quiet forecasts."""

from __future__ import annotations

import numpy as np

from autoformalism.research import constrained_memory_fit as profile
from autoformalism.research.trajectory_shape_revision import SHAPE_POLICY


def quiet_constraints(
    fitting: list[dict], target: str, parent_fitting_panel: dict, scale: float
) -> list[dict]:
    """Protect each applicable quiet-event check passed by the retained parent."""
    panel = parent_fitting_panel["events"]
    ids = [r["id"] for r in fitting]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(panel)
        or any(not isinstance(k, str) or not k.startswith("train_") for k in ids)
    ):
        raise ValueError(
            "Quiet protection requires exactly the parent's fitting events"
        )
    tolerance = float(scale) * SHAPE_POLICY["absolute_floor_training_sd"]
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Require a positive finite fitting-event tolerance")
    bounds = []
    for row in sorted(fitting, key=lambda r: r["id"]):
        event = row["id"]
        observed = np.asarray(row["targets"][target], dtype=float)
        if (
            observed.shape != (len(row["time"]),)
            or len(observed) < 3
            or not np.isfinite(observed).all()
        ):
            raise ValueError("Expected finite fitting observations on the event grid")
        score = panel[event]
        if "error" in score:
            continue
        passed = score["features"]["quiet_level"]
        if (passed is not None and type(passed) is not bool) or (
            passed is not None
        ) != (np.ptp(observed) <= tolerance):
            raise ValueError(
                "Quiet applicability disagrees with the fitting observations"
            )
        if passed:
            bounds.append(
                {
                    "event": event,
                    "observed_values": observed.tolist(),
                    "tolerance": tolerance,
                }
            )
    return bounds


def audit_quiet(constraints: list[dict], predictions: dict) -> dict:
    """Apply both conjuncts of the original quiet check directly on sampled rollouts."""
    rows = []
    seen = set()
    for c in constraints:
        key, limit = c["event"], c["tolerance"]
        if (
            not isinstance(key, str)
            or not key.startswith("train_")
            or key in seen
            or key not in predictions
        ):
            raise ValueError("Expected distinct protected fitting events and forecasts")
        seen.add(key)
        observed, predicted = (
            np.asarray(v, dtype=float) for v in (c["observed_values"], predictions[key])
        )
        if (
            not np.isfinite(limit)
            or limit <= 0
            or predicted.shape != observed.shape
            or observed.ndim != 1
            or len(observed) < 3
            or not np.isfinite(observed).all()
            or not np.isfinite(predicted).all()
            or np.ptp(observed) > limit
        ):
            raise ValueError("Invalid quiet forecast, observation or tolerance")
        span = float(np.ptp(predicted))
        error = float(np.max(np.abs(predicted - observed)))
        rows.append(
            {
                "event": key,
                "tolerance": float(limit),
                "forecast_range": span,
                "maximum_pointwise_error": error,
                "passed": span <= limit and error <= limit,
            }
        )
    return {
        "applicable": bool(rows),
        "passed": all(r["passed"] for r in rows),
        "rows": rows,
    }


def _joint_design(a, turns, rhs, design, offset, quiet):
    """Encode each range using one auxiliary lower level relative to measured y(0)."""
    n = a.shape[1]
    m = len(quiet)
    rows = [np.pad(turns, ((0, 0), (0, m)))]
    limits = [rhs]
    for j, c in enumerate(quiet):
        key = c["event"]
        target = np.asarray(c["observed_values"])
        tol = c["tolerance"]
        data = np.pad(design[key], ((0, 0), (0, m)))
        point = target - offset[key]
        rows.extend((data, -data))
        limits.extend((point - tol, -point - tol))
        above_level = data.copy()
        above_level[:, n + j] = -1.0
        relative_origin = target[0] - offset[key]
        rows.extend((above_level, -above_level))
        limits.extend((relative_origin, -relative_origin - tol))
    return np.pad(a, ((0, 0), (0, m))), np.vstack(rows), np.concatenate(limits)


def fit_quiet_cell(
    model: dict,
    events: dict,
    turns: list[dict],
    driver: int,
    matrix: np.ndarray,
    original: np.ndarray,
    scale: float,
    feedback: float,
    decay: float,
    quiet: list[dict],
) -> dict:
    """Minimize the original equal-event loss at fixed rates under both protections.

    Numerical LP status concerns this cell's floating design. Only endpoints
    whose original-equation rollouts pass every turn and quiet check are returned.
    Auxiliary levels belong to the constraint representation and are discarded.
    """
    truth = {k: e.target for k, e in events.items()}
    audit_quiet(quiet, truth)
    floor = scale * SHAPE_POLICY["absolute_floor_training_sd"]
    for c in quiet:
        if c["tolerance"] != floor or not np.array_equal(
            truth[c["event"]], c["observed_values"]
        ):
            raise ValueError(
                "Quiet constraints differ from fitting observations or tolerance"
            )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _solve_cell(
                model,
                events,
                turns,
                driver,
                matrix,
                original,
                scale,
                feedback,
                decay,
                quiet,
            )
    except profile.NUMERIC_ERRORS as exc:
        return {"status": "unresolved", "reason": str(exc)}


def _largest_cuts(quiet, design, offset, x, pad):
    """Separate every quiet lower bound, upper bound and pairwise range at x."""
    for bound in quiet:
        key = bound["event"]
        observed = np.asarray(bound["observed_values"])
        floor = bound["tolerance"] - pad
        h, fixed = design[key], offset[key]
        curve = fixed + h @ x
        error = curve - observed
        lo, hi = int(np.argmin(error)), int(np.argmax(error))
        low, high = int(np.argmin(curve)), int(np.argmax(curve))
        if -error[lo] > floor:
            yield (
                (key, "lower", lo),
                h[lo],
                observed[lo] - fixed[lo] - bound["tolerance"],
            )
        if error[hi] > floor:
            yield (
                (key, "upper", hi),
                -h[hi],
                fixed[hi] - observed[hi] - bound["tolerance"],
            )
        if curve[high] - curve[low] > floor:
            yield (
                (key, "range", high, low),
                h[low] - h[high],
                fixed[high] - fixed[low] - bound["tolerance"],
            )


def _bounded_separation(a, turn_c, turn_rhs, quiet, design, offset, scale, solve):
    """Solve relaxed convex subproblems, adding at most three cuts per quiet event.

    A verified optimum of a relaxation, feasible on all original rows, is also
    optimal for the full problem under the same numerical certificate. Rows
    outside the relaxation have zero dual multipliers. A padded fit has only
    the feasibility claim for the original constraints.
    """
    cuts = {}
    calls = 0
    reason = "separation_limit"
    for pad in (0.0, 1e-9 * scale):
        for _ in range(24):
            rows, rhs = turn_c, turn_rhs
            if cuts:
                vectors, values = zip(*cuts.values(), strict=True)
                rows, rhs = np.vstack([turn_c, *vectors]), np.r_[turn_rhs, values]
            # Report infeasibility only for the untightened floating problem.
            if pad == 0 and profile._phase_one(rows, rhs, a) == 2:
                return {
                    "status": "conditional_lp_infeasible",
                    "lp_status": 2,
                    "separation_solves": calls,
                    "quiet_cut_count": len(cuts),
                }
            calls += 1
            try:
                fitted, linear = solve(
                    a,
                    rows,
                    rhs,
                    pad,
                    {
                        "constraint_form": "separated_sample_pairs",
                        "separation_solves": calls,
                        "quiet_cut_count": len(cuts),
                        "auxiliary_lower_levels": 0,
                    },
                )
            except profile.NUMERIC_ERRORS as exc:
                reason = str(exc)
                break
            if fitted["audit"]["passed"] and fitted["quiet_audit"]["passed"]:
                return fitted
            count = len(cuts)
            for label, h, minimum in _largest_cuts(quiet, design, offset, linear, pad):
                cuts[label] = (h, minimum)
            if len(cuts) == count:
                reason = "separation_replay_boundary"
                break
    return {
        "status": "unresolved",
        "reason": reason,
        "separation_solves": calls,
        "quiet_cut_count": len(cuts),
    }


def _solve_cell(
    model, events, turns, driver, matrix, original, scale, feedback, decay, quiet
):
    base, basis, design, offset, a, b, turn_c, turn_rhs = profile._design(
        model, events, driver, matrix, original, feedback, decay, turns, scale
    )

    def solve(objective, rows, limits, pad, details):
        lower = np.full(objective.shape[1], -np.inf)
        solution, _, audit = profile.constrained_least_squares(
            objective, b, lower, -lower, rows, -limits - pad, np.finfo(float).max
        )
        linear = solution[: a.shape[1]]
        receipt = {
            key: audit[key]
            for key in (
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
        fitted = profile._validate_endpoint(
            model,
            events,
            turns,
            scale,
            feedback,
            decay,
            base + basis @ linear[:-2],
            linear[-2],
            linear[-1],
            design,
            offset,
            linear,
            "conditional_optimum" if pad == 0 else "interior_replay",
            receipt | {"safety_pad": pad} | details,
        )
        forecasts = {}
        for bound in quiet:
            key = bound["event"]
            e = events[key]
            supplied = dict(zip(model["names"], e.signals.T, strict=True))
            forecasts[key] = profile.family.forecast(
                fitted["model"], e.time, e.target[0], supplied
            )
        fitted["quiet_audit"] = audit_quiet(quiet, forecasts)
        return fitted, linear

    a_joint, c, rhs = _joint_design(a, turn_c, turn_rhs, design, offset, quiet)
    reason = "joint_lp_unresolved"
    try:
        feasibility = profile._phase_one(c, rhs, a_joint)
    except profile.NUMERIC_ERRORS as exc:
        feasibility = None
        reason = str(exc)
    if feasibility == 2:
        return {"status": "conditional_lp_infeasible", "lp_status": feasibility}
    if feasibility == 0:
        try:
            for pad in (0.0, 1e-9 * scale):
                fitted, _ = solve(
                    a_joint,
                    c,
                    rhs,
                    pad,
                    {
                        "constraint_form": "auxiliary_lower_levels",
                        "lp_status": feasibility,
                        "auxiliary_lower_levels": len(quiet),
                    },
                )
                if fitted["audit"]["passed"] and fitted["quiet_audit"]["passed"]:
                    return fitted
            reason = "original_forecast_margin_failure"
        except profile.NUMERIC_ERRORS as exc:
            reason = str(exc)
    try:
        result = _bounded_separation(
            a, turn_c, turn_rhs, quiet, design, offset, scale, solve
        )
    except profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    if feasibility == 0 and result["status"] == "conditional_lp_infeasible":
        result |= {"status": "unresolved", "reason": "inconsistent_full_and_relaxed_lp"}
    return result | {
        "primary_status": "unresolved",
        "primary_reason": reason,
        "primary_lp_status": feasibility,
        "fallback_status": result["status"],
    }
