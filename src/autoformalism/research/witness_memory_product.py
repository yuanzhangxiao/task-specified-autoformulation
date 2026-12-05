"""Fit one centered input product in the target, its existing memory, or both."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import fsum

import numpy as np
from scipy.linalg import expm

from autoformalism.research import constrained_memory_fit as profile
from autoformalism.research import local_scalar_extension as family
from autoformalism.research import quiet_memory_fit as joint
from autoformalism.research import witness_quadratic_fit as direct
from autoformalism.research import witness_term_nomination as nomination
from autoformalism.research.memory_turn_constraints import audit_turns

prepare = direct.prepare
ROUTES = {
    "direct": ("quadratic",),
    "memory": ("quadratic_memory",),
    "both": ("quadratic", "quadratic_memory"),
}


@lru_cache(maxsize=2048)
def _transition(h: float, a: float, d: float) -> np.ndarray:
    """Propagate unit direct, delayed, and hidden responses over one interval."""
    # Fractional time s in [0, 1]. Last three coordinates are P, dP/ds, d²P/ds².
    matrix = np.zeros((6, 6))
    matrix[0, [0, 3]] = [a * h, h]
    matrix[1, [1, 2]] = [a * h, h]
    matrix[2, [2, 3]] = [-d * h, h]
    matrix[3, 4] = matrix[4, 5] = 1.0
    return expm(matrix)[:3]


def response_columns(time, poly, feedback: float, decay: float) -> np.ndarray:
    """Convolve interval polynomials p0+p1*s+p2*s² with each causal response."""
    t = family.scalar._time(time)
    p = np.asarray(poly, dtype=float)
    if (
        p.shape != (len(t) - 1, 3)
        or not np.isfinite(p).all()
        or not np.isfinite([feedback, decay]).all()
        or decay <= 0
    ):
        raise ValueError(
            "Expected finite quadratic intervals, feedback and positive decay"
        )
    durations, inverse = np.unique(np.diff(t), return_inverse=True)
    steps = np.stack(
        [_transition(float(h), float(feedback), float(decay)) for h in durations]
    )
    remap = [0] if len(durations) == 1 else inverse
    steps = steps[remap]
    drive = (steps[:, :, 3:] @ (p * [1.0, 1.0, 2.0])[:, :, None])[:, :, 0]
    advance = family.lag._advance
    instant = advance(steps[:, 0, 0], drive[:, 0])
    latent = advance(steps[:, 2, 2], drive[:, 2])
    delayed = advance(steps[:, 1, 1], drive[:, 1] + steps[:, 1, 2] * latent[:-1])
    out = np.column_stack((instant, delayed))
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite forced memory response")
    return out


def _columns(t, x, names, term, feedback, decay):
    idx = [names.index(n) for n in term["inputs"]]
    centered = x[:, idx] - term["centers"]
    iv = family.product._intervals(t, centered, (0, 1))
    return response_columns(t, np.column_stack(iv[-3:]), feedback, decay)


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Forecast from the observed initial target and supplied input histories."""
    if "kind" not in model:
        return family.scalar.forecast(model, time, initial, supplied)
    base = direct.forecast(model, time, initial, supplied)
    term = model.get("quadratic_memory")
    if term is None:
        return base
    names = model["names"]
    if (
        model["kind"] != "lag"
        or len(term["inputs"]) != 2
        or len(term["centers"]) != 2
        or not set(term["inputs"]) <= set(names)
        or not np.isfinite([term["coefficient"], *term["centers"]]).all()
    ):
        raise ValueError("Invalid memory product or missing memory equation")
    t = family.scalar._time(time)
    x = family.scalar._signals(supplied, names, t)
    M, theta = family._structure(model, names)
    delayed = _columns(t, x, names, term, float(M[1] @ theta), model["decay"])[:, 1]
    curve = base + term["coefficient"] * delayed
    if not np.isfinite(curve).all():
        raise FloatingPointError("Nonfinite forecast with forced memory")
    return curve


def _contrast_audit(bounds, curves):
    rows = []
    for bound in bounds:
        i = bound["index"]
        weighted = [
            float(Fraction(w)) * curves[key][i] for key, w in bound["weights"].items()
        ]
        predicted = fsum(weighted)
        minval = bound["minimum_change"]
        slack = bound["sign"] * predicted - minval
        roundoff = 64 * np.finfo(float).eps * fsum(abs(v) for v in weighted)
        tolerance = min(roundoff, 1e-8 * minval)
        rows.append(
            dict(
                bound,
                forecast_contrast=predicted,
                margin_slack=slack,
                tolerance=tolerance,
                passed=bool(slack >= -tolerance),
            )
        )
    return {
        "applicable": bool(bounds),
        "passed": all(r["passed"] for r in rows),
        "rows": rows,
    }


def _validate_bounds(problem, bounds):
    """Check measured contrasts and exact cancellations of affine histories."""
    cancellations = []
    for b in bounds:
        keys, i = list(b["weights"]), b["index"]
        if (
            not keys
            or not set(keys) <= problem.events.keys()
            or type(i) is not int
            or i < 0
            or type(b["sign"]) is not int
            or b["sign"] not in (-1, 1)
            or not np.isfinite(b["minimum_change"])
            or b["minimum_change"] <= 0
        ):
            raise ValueError("Invalid signed fitting-event contrast")
        events = [problem.events[k] for k in keys]
        weights = [Fraction(b["weights"][k]) for k in keys]
        if (
            any(not np.array_equal(e.time, events[0].time) for e in events)
            or i >= len(events[0].time)
            or not any(weights)
        ):
            raise ValueError(
                "Contrast requires aligned fitting grids and nonzero weights"
            )

        def exact(samples, weights=weights):
            return sum(
                w * Fraction(float(v)) for w, v in zip(weights, samples, strict=True)
            )

        observed = exact(e.target[i] for e in events)
        if b["sign"] * observed < Fraction(float(b["minimum_change"])):
            raise ValueError("Minimum contrast exceeds the observed fitting contrast")
        # If offsets, initials and all affine forcing cancel exactly, their
        # design coefficients are zero even if numerical rollouts differ by ulps.
        cancellations.append(
            not sum(weights)
            and not exact(e.target[0] for e in events)
            and all(
                not exact(s)
                for s in zip(*(e.signals[: i + 1].flat for e in events), strict=True)
            )
        )
    return cancellations


def _weighted_columns(events, names, term, bound, feedback, decay):
    """Cancel rational input products before propagation, including between knots."""
    i = bound["index"]
    if i == 0:
        return np.zeros(2)
    indices = [names.index(n) for n in term["inputs"]]
    centers = list(map(Fraction, term["centers"]))
    traces, times = {}, {}
    for key in bound["weights"]:
        event = events[key]
        left, right = (
            tuple(Fraction(float(v)) - center for v in event.signals[: i + 1, j])
            for j, center in zip(indices, centers, strict=True)
        )
        traces[key] = nomination._product(left, right)
        times[key] = event.time[: i + 1]
    poly, _ = nomination._prefix(traces, bound, times)
    return response_columns(
        next(iter(times.values())),
        np.asarray(poly, float).reshape(-1, 3),
        feedback,
        decay,
    )[-1]


def _fit(problem, feedback, decay, term, keys, bounds, canceled):
    model, events = problem.model, problem.events
    names, matrix = model["names"], problem.matrix
    base, basis = profile._coordinates(matrix, problem.original, feedback)
    fixed, parameters = matrix @ base, matrix @ basis
    fixed[1], parameters[1, :] = feedback, feedback
    design, offset, weighted, residual = {}, {}, [], []
    for k, e in events.items():
        x, t = e.signals, e.time
        offset[k] = family.scalar._rollout(t, x, e.target[0], fixed)
        cols = [family.scalar._rollout(t, x, 0.0, col) for col in parameters.T]
        if decay is not None:
            ix = names.index(model["drivers"][0])
            u = x[:, [ix]] - model["input_centers"][0]
            cols.extend(family.lag._design(t, u, [0], [-feedback, decay])[:, -2:].T)
        if keys:
            phi = _columns(t, x, names, term, feedback, 1.0 if decay is None else decay)
            cols.extend(phi[:, int(key == "quadratic_memory")] for key in keys)
        design[k] = np.column_stack(cols) if cols else np.empty((len(t), 0))
        w = 1 / (problem.scale * np.sqrt(len(t) * len(events)))
        weighted.append(w * design[k])
        residual.append(w * (offset[k] - e.target))
    A, b = np.vstack(weighted), np.concatenate(residual)
    rows, lower = [], []
    for c in problem.turns:
        k, i, j, s = c["event"], c["first"], c["last"], c["sign"]
        rows.append(s * (design[k][j] - design[k][i]))
        lower.append(c["minimum_change"] - s * (offset[k][j] - offset[k][i]))
    for bound, cancels in zip(bounds, canceled, strict=True):
        i = bound["index"]
        ws = {
            k: bound["sign"] * float(Fraction(v)) for k, v in bound["weights"].items()
        }
        h = sum(w * design[k][i] for k, w in ws.items())
        fixed_offset = fsum(w * offset[k][i] for k, w in ws.items())
        if cancels:
            h[: A.shape[1] - len(keys)] = 0.0
            fixed_offset = 0.0
        if keys:
            response = _weighted_columns(
                events, names, term, bound, feedback, 1.0 if decay is None else decay
            )
            h[-len(keys) :] = [
                bound["sign"] * response[int(key == "quadratic_memory")] for key in keys
            ]
        rows.append(h)
        lower.append(bound["minimum_change"] - fixed_offset)
    C = np.vstack(rows) if rows else np.empty((0, A.shape[1]))
    rhs = np.array(lower)

    def evaluate(x, status, cert):
        theta = base + basis @ x[: basis.shape[1]]
        terms = [
            v | {"coefficient": float(y)}
            for y, v in zip(theta, model["terms"], strict=True)
        ]
        fitted = model | {"terms": terms, "optimizer_status": status}
        if decay is not None:
            g, z = x[basis.shape[1] : basis.shape[1] + 2]
            fitted.update(decay=decay, gain=float(g), latent_initial=float(z))
        for key, gain in zip(keys, x[len(x) - len(keys) :], strict=True):
            fitted[key] = term | {"coefficient": float(gain)}
        curves, losses = {}, []
        for k, e in events.items():
            u = dict(zip(names, e.signals.T, strict=True))
            y = forecast(fitted, e.time, float(e.target[0]), u)
            atol = 2e-9 * max(1.0, problem.scale, float(np.max(abs(y))))
            if not np.allclose(y, offset[k] + design[k] @ x, rtol=0.0, atol=atol):
                raise ArithmeticError(
                    "Linear design disagrees with original ODE replay"
                )
            curves[k] = y
            losses.append(np.mean(((y - e.target) / problem.scale) ** 2))
        fitted["train_nmse"] = loss = float(np.mean(losses))
        return {
            "status": status,
            "model": fitted,
            "train_nmse": loss,
            "certificate": cert,
            "audit": audit_turns(problem.turns, curves),
            "quiet_audit": joint.audit_quiet(problem.quiet, curves),
            "contrast_audit": _contrast_audit(bounds, curves),
        }

    def feasible(out):
        return (
            (not problem.turns or out["audit"]["passed"])
            and out["quiet_audit"]["passed"]
            and out["contrast_audit"]["passed"]
        )

    if A.shape[1] == 0:
        out = evaluate(np.empty(0), "fixed_forecast", {})
        return out if feasible(out) else {"status": "fixed_forecast_infeasible"}
    if not len(rows) and not problem.quiet:
        x, cert = profile._unconstrained(A, b)
        return evaluate(x, "unconstrained_optimum", cert)

    def solve(obj, ineq, minimum, pad, details):
        inf = np.full(obj.shape[1], np.inf)
        x, _, cert = profile.constrained_least_squares(
            obj, b, -inf, inf, ineq, -minimum - pad, np.finfo(float).max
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
        linear = x[: A.shape[1]]
        out = evaluate(
            linear,
            "conditional_optimum" if pad == 0 else "interior_replay",
            receipt | {"safety_pad": pad} | details,
        )
        return out, linear

    objective, restrictions, limits = joint._joint_design(
        A, C, rhs, design, offset, problem.quiet
    )
    phase = None
    reason = "primary_feasibility_unresolved"
    try:
        phase = profile._phase_one(restrictions, limits, objective)
        if phase == 2:
            return {"status": "conditional_lp_infeasible", "lp_status": 2}
        if phase == 0:
            reason = "original_forecast_margin_failure"
            for pad in (0.0, 1e-9 * problem.scale):
                out, _ = solve(
                    objective,
                    restrictions,
                    limits,
                    pad,
                    {"constraint_form": "auxiliary_lower_levels"},
                )
                if feasible(out):
                    return out
    except profile.NUMERIC_ERRORS as exc:
        reason = str(exc)

    def separated(*args):
        out, x = solve(*args)
        # The historical separator uses audit.passed to gate all non-quiet rows.
        # Restore the turn-only audit before returning the result.
        return out | {
            "turn_audit": out["audit"],
            "audit": {
                "passed": (not problem.turns or out["audit"]["passed"])
                and out["contrast_audit"]["passed"]
            },
        }, x

    result = joint._bounded_separation(
        A, C, rhs, problem.quiet, design, offset, problem.scale, separated
    )
    if "turn_audit" in result:
        result["audit"] = result.pop("turn_audit")
    if phase == 0 and result["status"] == "conditional_lp_infeasible":
        result = {"status": "unresolved", "reason": "inconsistent_full_and_relaxed_lp"}
    return result | {"primary_status": "unresolved", "primary_reason": reason}


def fit_cell(
    problem,
    feedback: float,
    decay: float | None,
    pair=None,
    *,
    route: str = "both",
    contrast_bounds=(),
) -> dict:
    """Fit the registered equation at one rate pair under the declared inequalities."""
    if route not in ROUTES:
        raise ValueError("Unknown product route")
    if (
        not np.isfinite(feedback)
        or ((decay is None) != (problem.model["kind"] == "scalar"))
        or (decay is not None and (not np.isfinite(decay) or decay <= 0))
        or (pair is not None and route != "direct" and decay is None)
    ):
        raise ValueError(
            "Expected finite rates and an existing lag for a memory product"
        )
    spec = direct._pair_spec(problem, pair)
    bounds = tuple(contrast_bounds)
    canceled = _validate_bounds(problem, bounds)
    if not bounds and (spec is None or route == "direct"):
        result = direct.fit_cell(problem, feedback, decay, pair)
        if "model" in result:
            result["contrast_audit"] = _contrast_audit((), {})
        return result
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            out = _fit(
                problem,
                float(feedback),
                decay,
                spec,
                ROUTES[route] if spec else (),
                bounds,
                canceled,
            )
    except profile.NUMERIC_ERRORS as exc:
        out = {"status": "unresolved", "reason": str(exc)}
    return out | {"feedback": float(feedback), "decay": decay}
