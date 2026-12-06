"""Add one input product to a fitted two-equation family at fixed response rates."""

from __future__ import annotations

import numpy as np

from autoformalism.research import witness_memory_product as product
from autoformalism.research import witness_range_fit as protected
from autoformalism.research.witness_quadratic_fit import Problem


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Roll out both original equations and the extra forcing on the public knots."""
    base = product.forecast(model, time, initial, supplied)
    if "added_input_product" not in model:
        return base
    term = model["added_input_product"]
    route = term["route"]
    names = model["names"]
    if (
        model.get("kind") != "lag"
        or route not in ("direct", "memory")
        or len(term["inputs"]) != 2
        or len(term["centers"]) != 2
        or not set(term["inputs"]) <= set(names)
        or not np.isfinite([*term["centers"], term["coefficient"]]).all()
    ):
        raise ValueError("Invalid additional input product")
    t = product.family.scalar._time(time)
    inputs = product.family.scalar._signals(supplied, names, t)
    matrix, coefficients = product.family._structure(model, names)
    feedback = float(matrix[1] @ coefficients)
    if route == "direct":
        extra = product.direct._product_column(t, inputs, feedback, names, term)
    else:
        extra = product._columns(t, inputs, names, term, feedback, model["decay"])[:, 1]
    result = base + term["coefficient"] * extra
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite forecast with the additional input product")
    return result


def _fit(problem, rates, first, extra, route, bounds, canceled, endpoints, ranges):
    ep = protected.ep
    names = problem.model["names"]
    base, basis, original, offset, a, b = ep._design(problem, *rates, first)
    if endpoints or problem.turns or bounds:
        h, rhs = ep._rows(
            problem, endpoints, original, offset, bounds, canceled, first, *rates
        )
    else:
        h, rhs = np.empty((0, a.shape[1])), np.empty(0)
    # Append exactly one free gain. At each input interval the product of the
    # original linear interpolants is quadratic, including when both inputs vary.
    direct_or_memory = int(route == "memory")
    design, col, weighted = {}, {}, []
    for k, e in problem.events.items():
        phi = product._columns(e.time, e.signals, names, extra, *rates)
        col[k] = phi[:, [direct_or_memory]]
        design[k] = np.column_stack((original[k], col[k]))
        weighted.append(col[k] / (problem.scale * np.sqrt(len(e.time) * len(original))))
    a = np.column_stack((a, np.vstack(weighted)))
    # The inherited bound rows already account for cancellation of affine
    # histories. Compute the additional column of each signed contrast by
    # cancelling polynomial inputs before their convolution.
    extra_rows, _ = ep._endpoint_rows(problem, endpoints, col, offset)
    values = [float(row[0]) for row in extra_rows]
    for turn in problem.turns:
        curve = col[turn["event"]][:, 0]
        values.append(turn["sign"] * (curve[turn["last"]] - curve[turn["first"]]))
    for bound in bounds:
        response = product._weighted_columns(
            problem.events, names, extra, bound, *rates
        )
        values.append(bound["sign"] * response[direct_or_memory])
    h = np.column_stack((h, values))
    objective, matrix, limits = ep.quiet._joint_design(
        a, h, rhs, design, offset, problem.quiet
    )
    objective, matrix, limits = protected._extend(
        objective, matrix, limits, design, offset, ranges
    )
    inf = np.full(objective.shape[1], np.inf)
    reason = "unsatisfied original-equation audit"
    # A feasible unconstrained minimum is also a constrained minimum. Check
    # it cheaply on the tabulated design before replaying the original ODE.
    attempts = [("unconstrained", 0.0)]
    if len(limits):
        attempts.extend([("constrained", 0.0), ("constrained", 1e-9 * problem.scale)])
    for method, pad in attempts:
        try:
            if method == "unconstrained":
                solution, cert = product.profile._unconstrained(a, b)
                if np.any(h @ solution < rhs):
                    continue
            else:
                if (
                    pad == 0
                    and product.profile._phase_one(matrix, limits, objective) == 2
                ):
                    return {"status": "conditional_lp_infeasible", "lp_status": 2}
                solution, _, cert = product.profile.constrained_least_squares(
                    objective, b, -inf, inf, matrix, -limits - pad, np.finfo(float).max
                )
        except product.profile.NUMERIC_ERRORS as exc:
            reason = str(exc)
            continue
        x = solution[: a.shape[1]]
        theta = base + basis @ x[:-5]
        status = "conditional_optimum" if pad == 0 else "interior_replay"
        model = problem.model | {
            "terms": [
                t | {"coefficient": float(z)}
                for t, z in zip(problem.model["terms"], theta, strict=True)
            ],
            "gain": float(x[-5]),
            "latent_initial": float(x[-4]),
            "decay": rates[1],
            "quadratic": first | {"coefficient": float(x[-3])},
            "quadratic_memory": first | {"coefficient": float(x[-2])},
            "added_input_product": extra
            | {"coefficient": float(x[-1]), "route": route},
            "optimizer_status": status,
        }
        curves = {}
        for k, e in problem.events.items():
            y = forecast(
                model, e.time, e.target[0], dict(zip(names, e.signals.T, strict=True))
            )
            atol = 2e-9 * max(1.0, problem.scale, float(np.max(abs(y))))
            if not np.allclose(y, offset[k] + design[k] @ x, rtol=0.0, atol=atol):
                raise ArithmeticError(
                    "Additional-product ODE replay differs from design"
                )
            curves[k] = y
        audits = protected._audit(problem, curves, endpoints, ranges, bounds)
        if protected._passed(audits):
            model["train_nmse"] = loss = protected._loss(problem, curves)
            if not np.isfinite(loss):
                raise ArithmeticError("Nonfinite original-equation fitting loss")
            return {
                "status": status,
                "model": model,
                "train_nmse": loss,
                "certificate": {
                    k: cert[k]
                    for k in (
                        "normalized_kkt_residual",
                        "complementarity_residual",
                        "kkt_tolerance",
                        "primal_tolerance",
                        "design_rank",
                        "stationarity",
                        "rank",
                    )
                    if k in cert
                }
                | {"safety_pad": pad, "method": method},
                **audits,
            }
    return {"status": "unresolved", "reason": reason}


def fit_cell(
    problem: Problem,
    feedback: float,
    decay: float,
    term,
    addition,
    *,
    route: str = "direct",
    endpoints=(),
    ranges=(),
    contrast_bounds=(),
) -> dict:
    """Jointly refit original gains and one new gain under inherited protections."""
    rates = (float(feedback), float(decay))
    if (
        problem.model["kind"] != "lag"
        or not np.isfinite(rates).all()
        or decay <= 0
        or route not in ("direct", "memory")
        or any(not k.startswith("train_") for k in problem.events)
    ):
        raise ValueError(
            "Expected training events, finite one-memory rates and a valid route"
        )
    first, extra = (product.direct._pair_spec(problem, t) for t in (term, addition))
    if not first or not extra or sorted(first["inputs"]) == sorted(extra["inputs"]):
        raise ValueError("The additional product must differ from the existing product")
    protected._validate(problem, endpoints, ranges)
    bounds = tuple(contrast_bounds)
    canceled = product._validate_bounds(problem, bounds)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _fit(
                problem,
                rates,
                first,
                extra,
                route,
                bounds,
                canceled,
                endpoints,
                ranges,
            )
    except product.profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return result | {"feedback": rates[0], "decay": rates[1]}
