"""Fit a shared scalar or single-lag equation with one nominated input product.

Both inputs are evaluated on their original linear interpolants. A fixed target
feedback and lag decay give an affine forecast in all remaining coefficients.
All observations beyond the fitting panel are excluded from construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autoformalism.research import constrained_memory_fit as profile
from autoformalism.research import local_scalar_extension as family
from autoformalism.research import quiet_memory_fit as joint
from autoformalism.research.memory_turn_constraints import audit_turns


@dataclass
class Problem:
    """Fixed fitting observations, scalar support, optional lag and protected checks."""

    model: dict
    events: dict
    matrix: np.ndarray
    original: np.ndarray
    initial_centers: dict[str, float]
    scale: float
    turns: list[dict]
    quiet: list[dict]


def prepare(
    parent: dict,
    fitting: list[dict],
    turns: list[dict],
    quiet: list[dict],
    *,
    driver: str | None = None,
) -> Problem:
    """Freeze a matched support and its data-derived centers from fitting events."""
    if not fitting:
        raise ValueError("At least one fitting event is required")
    target = parent["target"]
    names = sorted(fitting[0]["supplied"])
    matrix, original = family._structure(parent, names)
    events = family.scalar._events(fitting, target, names)
    by_id = dict(zip(sorted(r["id"] for r in fitting), events, strict=True))
    values = {k: e.target for k, e in by_id.items()}
    scale = float(np.std(np.concatenate(list(values.values()))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Need positive finite fitting target variance")
    audit = audit_turns(turns, values)
    if turns and not audit["passed"]:
        raise ValueError("Turn inequalities cannot exclude fitting observations")
    for c in turns:
        if not np.array_equal(
            values[c["event"]][[c["first"], c["last"]]], c["observed_values"]
        ):
            raise ValueError("Turn constraints differ from fitting observations")
    joint.audit_quiet(quiet, values)
    for c in quiet:
        if c["tolerance"] != scale * joint.SHAPE_POLICY[
            "absolute_floor_training_sd"
        ] or not np.array_equal(values[c["event"]], c["observed_values"]):
            raise ValueError("Quiet constraints differ from fitting observations")

    centers = np.median(np.vstack([e.signals[0] for e in events]), axis=0)
    drivers = [] if driver is None else [driver]
    model = {
        "kind": "scalar" if driver is None else "lag",
        "target": target,
        "names": names,
        "terms": parent["terms"],
        "drivers": drivers,
        "input_centers": [],
    }
    if driver is not None:
        if driver not in names:
            raise ValueError("Undeclared lag driver")
        idx = names.index(driver)
        center = float(np.mean(np.concatenate([e.signals[:, idx] for e in events])))
        hidden = f"lag_{driver}"
        while hidden in {target, *names}:
            hidden += "_"
        model.update(input_centers=[center], latent_state=hidden)
    return Problem(
        model,
        by_id,
        matrix,
        original,
        dict(zip(names, map(float, centers), strict=True)),
        scale,
        turns,
        quiet,
    )


def _pair_spec(problem, pair):
    if pair is None:
        return None
    names = pair["inputs"] if isinstance(pair, dict) else pair
    if (
        not isinstance(names, (tuple, list))
        or len(names) != 2
        or any(n not in problem.initial_centers for n in names)
    ):
        raise ValueError("Expected two declared exogenous sources for a product")
    centers = [problem.initial_centers[n] for n in names]
    if isinstance(pair, dict) and (
        set(pair) != {"inputs", "centers"} or list(pair["centers"]) != centers
    ):
        raise ValueError("Product centers differ from fitting initial measurements")
    return {"inputs": list(names), "centers": centers}


def _product_column(t, signals, feedback, names, spec):
    """Exact convolution for the product of two piecewise-linear input signals."""
    idx = [names.index(n) for n in spec["inputs"]]
    x = signals[:, idx] - np.asarray(spec["centers"])
    iv = family.product._intervals(t, x, (0, 1))
    return family.product._trajectory(iv, 0.0, [0.0, feedback, 0.0, 0.0, 0.0, 0.0, 1.0])


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Roll out the fitted ODE from the measured initial value and public forcing."""
    base = family.forecast(model, time, initial, supplied)
    spec = model.get("quadratic")
    if spec is None:
        return base
    names = model["names"]
    if (
        len(spec["inputs"]) != 2
        or not set(spec["inputs"]) <= set(names)
        or len(spec["centers"]) != 2
        or not np.isfinite([*spec["centers"], spec["coefficient"]]).all()
    ):
        raise ValueError("Invalid fitted product")
    if spec["coefficient"] == 0:
        return base
    t = family.scalar._time(time)
    x = family.scalar._signals(supplied, names, t)
    support, coefs = family._structure(model, names)
    out = base + spec["coefficient"] * _product_column(
        t, x, float(support[1] @ coefs), names, spec
    )
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite quadratic forecast")
    return out


def _fit(problem, feedback, decay, spec):
    proto, events = problem.model, problem.events
    base, basis = profile._coordinates(problem.matrix, problem.original, feedback)
    fixed = problem.matrix @ base
    fixed[1] = feedback
    vectors = problem.matrix @ basis
    vectors[1, :] = feedback
    names = proto["names"]
    offsets, design, weighted, residuals = {}, {}, [], []
    is_lag = decay is not None
    for key, e in events.items():
        t, x = e.time, e.signals
        offsets[key] = family.scalar._rollout(t, x, e.target[0], fixed)
        columns = [family.scalar._rollout(t, x, 0.0, col) for col in vectors.T]
        if is_lag:
            idx = names.index(proto["drivers"][0])
            input_values = x[:, [idx]] - proto["input_centers"][0]
            response = family.lag._design(t, input_values, [0], [-feedback, decay])
            columns.extend(response[:, -2:].T)
        if spec is not None:
            columns.append(_product_column(t, x, feedback, names, spec))
        design[key] = np.column_stack(columns) if columns else np.empty((len(t), 0))
        weight = 1 / (problem.scale * np.sqrt(len(t) * len(events)))
        weighted.append(weight * design[key])
        residuals.append(weight * (offsets[key] - e.target))
    a, b = np.vstack(weighted), np.concatenate(residuals)
    changes, mins = [], []
    for c in problem.turns:
        k, i, j, sign = c["event"], c["first"], c["last"], c["sign"]
        changes.append(sign * (design[k][j] - design[k][i]))
        mins.append(c["minimum_change"] - sign * (offsets[k][j] - offsets[k][i]))
    turn_c = np.vstack(changes) if changes else np.empty((0, a.shape[1]))
    turn_rhs = np.asarray(mins)

    def evaluate(linear, status, receipt):
        scalar = base + basis @ linear[: basis.shape[1]]
        terms = [
            v | {"coefficient": float(w)}
            for v, w in zip(proto["terms"], scalar, strict=True)
        ]
        fitted = proto | {"terms": terms, "optimizer_status": status}
        if is_lag:
            gain, initial = linear[basis.shape[1] : basis.shape[1] + 2]
            fitted.update(gain=float(gain), latent_initial=float(initial), decay=decay)
        if spec is not None:
            fitted["quadratic"] = spec | {"coefficient": float(linear[-1])}
        curves, losses = {}, []
        for key, e in events.items():
            u = dict(zip(names, e.signals.T, strict=True))
            pred = forecast(fitted, e.time, float(e.target[0]), u)
            if not np.allclose(
                pred,
                offsets[key] + design[key] @ linear,
                rtol=0.0,
                atol=2e-9 * max(1.0, problem.scale, float(np.max(np.abs(pred)))),
            ):
                raise ValueError(
                    "Affine forecast design differs from original ODE replay"
                )
            curves[key] = pred
            losses.append(np.mean(((pred - e.target) / problem.scale) ** 2))
        loss = float(np.mean(losses))
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite fitted loss")
        fitted["train_nmse"] = loss
        return {
            "status": status,
            "model": fitted,
            "train_nmse": loss,
            "audit": audit_turns(problem.turns, curves),
            "quiet_audit": joint.audit_quiet(problem.quiet, curves),
            "certificate": receipt,
        }

    if a.shape[1] == 0:
        out = evaluate(np.empty(0), "fixed_forecast", {})
        if (not problem.turns or out["audit"]["passed"]) and out["quiet_audit"][
            "passed"
        ]:
            return out
        return {"status": "fixed_forecast_infeasible"}
    if not problem.turns and not problem.quiet:
        linear, receipt = profile._unconstrained(a, b)
        return evaluate(linear, "unconstrained_optimum", receipt)

    def solve(objective, rows, limits, pad, details):
        lower = np.full(objective.shape[1], -np.inf)
        x, _, cert = profile.constrained_least_squares(
            objective, b, lower, -lower, rows, -limits - pad, np.finfo(float).max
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
        linear = x[: a.shape[1]]
        out = evaluate(
            linear,
            "conditional_optimum" if not pad else "interior_replay",
            receipt | {"safety_pad": pad} | details,
        )
        # The separator expects a boolean constraint verdict even with zero rows.
        if not problem.turns:
            out["audit"]["passed"] = True
        return out, linear

    objective, c, rhs = joint._joint_design(
        a, turn_c, turn_rhs, design, offsets, problem.quiet
    )
    primary_reason = "joint_lp_unresolved"
    feasibility = None
    try:
        feasibility = profile._phase_one(c, rhs, objective)
        if feasibility == 2:
            return {"status": "conditional_lp_infeasible", "lp_status": 2}
        if feasibility == 0:
            primary_reason = "original_forecast_margin_failure"
            for pad in (0.0, 1e-9 * problem.scale):
                out, _ = solve(
                    objective,
                    c,
                    rhs,
                    pad,
                    {"constraint_form": "auxiliary_lower_levels"},
                )
                if out["audit"]["passed"] and out["quiet_audit"]["passed"]:
                    return out
    except profile.NUMERIC_ERRORS as exc:
        primary_reason = str(exc)
    fallback = joint._bounded_separation(
        a, turn_c, turn_rhs, problem.quiet, design, offsets, problem.scale, solve
    )
    if feasibility == 0 and fallback["status"] == "conditional_lp_infeasible":
        fallback = {
            "status": "unresolved",
            "reason": "inconsistent_full_and_relaxed_lp",
        }
    return fallback | {
        "primary_status": "unresolved",
        "primary_reason": primary_reason,
        "fallback_status": fallback["status"],
    }


def fit_cell(problem: Problem, feedback: float, decay: float | None, pair=None) -> dict:
    """Fit a fixed-rate cell under the registered quiet and turn constraints.

    An omitted pair denotes the matched affine control. Common target-feedback
    and decay budgets stay external. A numerical failure remains unresolved.
    """
    if (
        not np.isfinite(feedback)
        or ((decay is None) != (problem.model["kind"] == "scalar"))
        or (decay is not None and (not np.isfinite(decay) or decay <= 0))
    ):
        raise ValueError(
            "Expected a finite target feedback and a valid optional lag decay"
        )
    spec = _pair_spec(problem, pair)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            out = _fit(problem, float(feedback), decay, spec)
    except profile.NUMERIC_ERRORS as exc:
        out = {"status": "unresolved", "reason": str(exc)}
    if not problem.turns and "audit" in out:
        out["audit"]["passed"] = False
    return out | {"feedback": float(feedback), "decay": decay}
