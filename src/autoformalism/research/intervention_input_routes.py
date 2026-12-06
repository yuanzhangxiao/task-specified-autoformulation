"""One additional centered input product, acting on a level, memory or increment.

With continuous piecewise-linear supplied inputs, P=(u_i-c_i)(u_j-c_j)
is continuous and piecewise quadratic. The increment route adds g*dP/dt
to the target derivative. Equivalently y=z+gP with z(0)=y(0)-gP(0);
the coordinate change adds no freely initialized state.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

import numpy as np

from autoformalism.research import witness_input_revision as prior
from autoformalism.research import witness_memory_product as product
from autoformalism.research import witness_range_fit as protected
from autoformalism.research.witness_quadratic_fit import Problem

ROUTES = ("direct", "memory", "increment")


def _increment(t, poly, feedback, decay):
    """Convolve dP/dt exactly on each interval, including when slopes change."""
    step = np.diff(t)
    derivative = np.column_stack(
        (poly[:, 1] / step, 2 * poly[:, 2] / step, np.zeros_like(step))
    )
    return product.response_columns(t, derivative, feedback, decay)[:, 0]


def unit_response(time, supplied, names, term, feedback, decay, route) -> np.ndarray:
    """Evaluate the unit-gain contribution, initialized to zero, on supplied knots."""
    t = product.family.scalar._time(time)
    x = (
        product.family.scalar._signals(supplied, names, t)
        if isinstance(supplied, Mapping)
        else np.asarray(supplied, dtype=float)
    )
    if (
        x.shape != (len(t), len(names))
        or not np.isfinite(x).all()
        or route not in ROUTES
        or not np.isfinite([feedback, decay]).all()
        or decay <= 0
        or len(term["inputs"]) != 2
        or len(term["centers"]) != 2
        or not set(term["inputs"]) <= set(names)
        or not np.isfinite(term["centers"]).all()
    ):
        raise ValueError(
            "Expected a valid route, fitted rates and two supplied signals"
        )
    if route != "increment":
        return product._columns(t, x, names, term, feedback, decay)[
            :, int(route == "memory")
        ]
    idx = [names.index(n) for n in term["inputs"]]
    centered = x[:, idx] - term["centers"]
    intervals = product.family.product._intervals(t, centered, (0, 1))
    return _increment(t, np.column_stack(intervals[-3:]), feedback, decay)


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Roll out a saved model using the measured initial output on each event."""
    extra = model.get("added_input_product")
    if extra is None or extra["route"] != "increment":
        return prior.forecast(model, time, initial, supplied)
    if model.get("kind") != "lag" or not np.isfinite(extra["coefficient"]):
        raise ValueError("Invalid increment model")
    names = model["names"]
    matrix, theta = product.family._structure(model, names)
    response = unit_response(
        time,
        supplied,
        names,
        extra,
        float(matrix[1] @ theta),
        model["decay"],
        "increment",
    )
    curve = (
        product.forecast(model, time, initial, supplied)
        + extra["coefficient"] * response
    )
    if not np.isfinite(curve).all():
        raise FloatingPointError("Nonfinite forecast with increment product")
    return curve


def _weighted_increment(problem, term, bound, feedback, decay):
    """Cancel rational polynomial coefficients before differentiating the contrast."""
    i = bound["index"]
    if i == 0:
        return 0.0
    columns = [problem.model["names"].index(n) for n in term["inputs"]]
    traces, times = {}, {}
    for key in bound["weights"]:
        event = problem.events[key]
        args = [
            tuple(Fraction(float(v)) - Fraction(c) for v in event.signals[: i + 1, j])
            for j, c in zip(columns, term["centers"], strict=True)
        ]
        traces[key] = product.nomination._product(*args)
        times[key] = event.time[: i + 1]
    poly, _ = product.nomination._prefix(traces, bound, times)
    t = next(iter(times.values()))
    return _increment(t, np.asarray(poly, dtype=float).reshape(-1, 3), feedback, decay)[
        -1
    ]


def _increment_design(problem, rates, first, extra, endpoints, ranges, bounds):
    """Append the increment response to each inherited loss and constraint row."""
    base, basis, design, offset, a, b = protected.ep._design(problem, *rates, first)
    h, rhs, _ = protected._base_rows(
        problem, endpoints, design, offset, bounds, first, rates
    )
    cols = {
        k: unit_response(
            e.time, e.signals, problem.model["names"], extra, *rates, "increment"
        )[:, None]
        for k, e in problem.events.items()
    }
    weighted = [
        v / (problem.scale * np.sqrt(len(v) * len(cols))) for v in cols.values()
    ]
    a = np.column_stack((a, np.vstack(weighted)))
    rows, _ = protected.ep._endpoint_rows(problem, endpoints, cols, offset)
    extra_rows = [float(r[0]) for r in rows]
    for turn in problem.turns:
        y = cols[turn["event"]][:, 0]
        extra_rows.append(turn["sign"] * (y[turn["last"]] - y[turn["first"]]))
    extra_rows.extend(
        bound["sign"] * _weighted_increment(problem, extra, bound, *rates)
        for bound in bounds
    )
    h = np.column_stack((h, extra_rows))
    design = {k: np.column_stack((v, cols[k])) for k, v in design.items()}
    objective, matrix, limits = protected.ep.quiet._joint_design(
        a, h, rhs, design, offset, problem.quiet
    )
    objective, matrix, limits = protected._extend(
        objective, matrix, limits, design, offset, ranges
    )
    return base, basis, design, offset, a, b, h, rhs, objective, matrix, limits


def _replay(problem, rates, first, extra, base, basis, x, design, offset, status):
    """Reconstruct the physical coefficients and cross-check all fitting forecasts."""
    theta = base + basis @ x[:-5]
    model = problem.model | {
        "terms": [
            t | {"coefficient": float(v)}
            for t, v in zip(problem.model["terms"], theta, strict=True)
        ],
        "gain": float(x[-5]),
        "latent_initial": float(x[-4]),
        "decay": rates[1],
        "quadratic": first | {"coefficient": float(x[-3])},
        "quadratic_memory": first | {"coefficient": float(x[-2])},
        "added_input_product": extra
        | {"coefficient": float(x[-1]), "route": "increment"},
        "optimizer_status": status,
    }
    curves = {}
    for k, e in problem.events.items():
        supplied = dict(zip(model["names"], e.signals.T, strict=True))
        y = forecast(model, e.time, e.target[0], supplied)
        atol = 2e-9 * max(1.0, problem.scale, float(np.max(abs(y))))
        if not np.allclose(y, offset[k] + design[k] @ x, rtol=0.0, atol=atol):
            raise ArithmeticError("Increment ODE replay differs from its fitted design")
        curves[k] = y
    return model, curves


def _fit_increment(problem, rates, first, extra, endpoints, ranges, bounds):
    base, basis, design, offset, a, b, h, rhs, objective, matrix, limits = (
        _increment_design(problem, rates, first, extra, endpoints, ranges, bounds)
    )
    inf = np.full(objective.shape[1], np.inf)
    reason = "unsatisfied original-equation audit"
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
        status = "conditional_optimum" if pad == 0 else "interior_replay"
        model, curves = _replay(
            problem,
            rates,
            first,
            extra,
            base,
            basis,
            solution[: a.shape[1]],
            design,
            offset,
            status,
        )
        audits = protected._audit(problem, curves, endpoints, ranges, bounds)
        if protected._passed(audits):
            model["train_nmse"] = loss = protected._loss(problem, curves)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite fitted increment loss")
            fields = (
                "normalized_kkt_residual",
                "complementarity_residual",
                "kkt_tolerance",
                "primal_tolerance",
                "design_rank",
                "stationarity",
                "rank",
            )
            return {
                "status": status,
                "model": model,
                "train_nmse": loss,
                "certificate": {k: cert[k] for k in fields if k in cert}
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
    """Fit one extra gain at specified rates under the parent's joint constraints."""
    if route != "increment":
        return prior.fit_cell(
            problem,
            feedback,
            decay,
            term,
            addition,
            route=route,
            endpoints=endpoints,
            ranges=ranges,
            contrast_bounds=contrast_bounds,
        )
    rates = float(feedback), float(decay)
    if (
        problem.model["kind"] != "lag"
        or not np.isfinite(rates).all()
        or decay <= 0
        or any(not k.startswith("train_") for k in problem.events)
    ):
        raise ValueError(
            "Expected training events, finite feedback and positive memory decay"
        )
    first, extra = (product.direct._pair_spec(problem, p) for p in (term, addition))
    if not first or not extra or sorted(first["inputs"]) == sorted(extra["inputs"]):
        raise ValueError("The additional product must differ from the existing product")
    bounds = tuple(contrast_bounds)
    protected._validate(problem, endpoints, ranges)
    product._validate_bounds(problem, bounds)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _fit_increment(
                problem, rates, first, extra, endpoints, ranges, bounds
            )
    except product.profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return result | {"feedback": rates[0], "decay": rates[1]}
