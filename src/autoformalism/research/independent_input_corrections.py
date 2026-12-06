"""Fit separately weighted input terms while preserving a supplied scalar ODE.

For features P_i, y' = f(y,u) + sum(a_i P_i) + z and
z' = -d z + sum(b_i P_i), z(0) = 0. Both gains of each feature are
independent. The correction vanishes on any history where every P_i is zero.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise
from math import fsum

import numpy as np

from autoformalism.research import scalar_input_correction as predecessor
from autoformalism.research import witness_memory_product as product
from autoformalism.research import witness_range_fit as protected
from autoformalism.research.witness_quadratic_fit import Problem


def _check_terms(terms, names, *, initial_centers=None):
    if not isinstance(terms, (list, tuple)) or not terms:
        raise ValueError("Expected at least one input correction")
    seen = set()
    for t in terms:
        factors, centers = t["inputs"], t["centers"]
        if (
            not isinstance(factors, (list, tuple))
            or len(factors) not in (1, 2)
            or len(factors) != len(centers)
            or not set(factors) <= set(names)
            or not np.isfinite(centers).all()
        ):
            raise ValueError(
                "Each correction needs one or two centered supplied inputs"
            )
        key = tuple(sorted(factors))
        if key in seen:
            raise ValueError("Repeated input correction")
        seen.add(key)
        if initial_centers is not None and (
            set(t) != {"inputs", "centers"}
            or list(centers) != [initial_centers[n] for n in factors]
        ):
            raise ValueError("Correction centers differ from fitting initial values")


def unit_columns(time, signals, names, term, feedback, decay) -> np.ndarray:
    """Compute immediate and delayed unit responses on the supplied interpolants."""
    if len(term["inputs"]) == 2:
        return product._columns(time, signals, names, term, feedback, decay)
    (name,) = term["inputs"]
    (center,) = term["centers"]
    x = signals[:, names.index(name)] - center
    poly = np.column_stack((x[:-1], np.diff(x), np.zeros(len(x) - 1)))
    return product.response_columns(time, poly, feedback, decay)


def _columns(t, signals, names, terms, feedback, decay):
    return np.column_stack(
        [unit_columns(t, signals, names, term, feedback, decay) for term in terms]
    )


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Roll out the saved ODE from the observed initial target and zero memory."""
    terms, names, decay = model["corrections"], model["names"], model["decay"]
    _check_terms(terms, names)
    gains = [term[k] for term in terms for k in ("direct_gain", "memory_gain")]
    if (
        model.get("kind") != "scalar"
        or names != sorted(supplied)
        or not np.isfinite([decay, initial, *gains]).all()
        or decay <= 0
    ):
        raise ValueError("Invalid frozen scalar, correction gains or decay")
    scalar = product.family.scalar
    t = scalar._time(time)
    signals = scalar._signals(supplied, names, t)
    matrix, original = product.family._structure(model, names)
    coeff = matrix @ original
    y = (
        scalar._rollout(t, signals, initial, coeff)
        + _columns(t, signals, names, terms, coeff[1], decay) @ gains
    )
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite corrected forecast")
    return y


def _design(problem, terms, decay):
    coeff, names = problem.matrix @ problem.original, problem.model["names"]
    columns, offset, objective, residual = {}, {}, [], []
    for k, e in problem.events.items():
        offset[k] = product.family.scalar._rollout(
            e.time, e.signals, e.target[0], coeff
        )
        columns[k] = _columns(e.time, e.signals, names, terms, coeff[1], decay)
        w = 1 / (problem.scale * np.sqrt(len(e.time) * len(problem.events)))
        objective.append(w * columns[k])
        residual.append(w * (offset[k] - e.target))
    return columns, offset, np.vstack(objective), np.concatenate(residual)


def _weighted(problem, term, bound, feedback, decay):
    """Cancel rational forcing histories before propagating each contrast column."""
    events, names = problem.events, problem.model["names"]
    if len(term["inputs"]) == 2:
        return product._weighted_columns(events, names, term, bound, feedback, decay)
    i = bound["index"]
    if i == 0:
        return np.zeros(2)
    j = names.index(term["inputs"][0])
    weights = {k: Fraction(w) for k, w in bound["weights"].items()}
    center = Fraction(term["centers"][0])
    values = [
        sum(
            w * (Fraction(float(events[k].signals[t, j])) - center)
            for k, w in weights.items()
        )
        for t in range(i + 1)
    ]
    poly = np.array([[float(v), float(u - v), 0.0] for v, u in pairwise(values)])
    time = events[next(iter(weights))].time[: i + 1]
    return product.response_columns(time, poly, feedback, decay)[-1]


def _constraints(problem, terms, decay, endpoints, bounds, columns, offset, canceled):
    rates = (float(problem.matrix[1] @ problem.original), decay)
    rows, rhs, _ = protected._base_rows(
        problem, endpoints, columns, offset, (), None, rates
    )
    extra, limits = [], []
    for bound, cancels in zip(bounds, canceled, strict=True):
        i, sign = bound["index"], bound["sign"]
        fixed = (
            0.0
            if cancels
            else fsum(
                float(Fraction(w)) * offset[k][i] for k, w in bound["weights"].items()
            )
        )
        extra.append(
            sign
            * np.concatenate(
                [_weighted(problem, term, bound, *rates) for term in terms]
            )
        )
        limits.append(bound["minimum_change"] - sign * fixed)
    if not extra:
        return rows, rhs
    return np.vstack((rows, extra)), np.r_[rhs, limits]


def _fit(problem, terms, decay, endpoints, ranges, bounds, canceled):
    columns, offset, obj, residual = _design(problem, terms, decay)
    matrix, limits = _constraints(
        problem, terms, decay, endpoints, bounds, columns, offset, canceled
    )
    obj, matrix, limits = protected.ep.quiet._joint_design(
        obj, matrix, limits, columns, offset, problem.quiet
    )
    obj, matrix, limits = protected._extend(
        obj, matrix, limits, columns, offset, ranges
    )
    profile = product.profile
    if len(matrix):
        phase = profile._phase_one(matrix, limits, obj)
        if phase != 0:
            proof = (
                predecessor._conflict(
                    problem, endpoints, ranges, bounds, matrix, limits
                )
                if phase == 2
                else None
            )
            return {
                "status": "conditional_lp_infeasible" if phase == 2 else "unresolved",
                "lp_status": phase,
                "conflict": proof,
            }
    reason = "forecast_at_numerical_boundary"
    inf = np.full(obj.shape[1], np.inf)
    for pad in (0.0, 1e-9 * problem.scale):
        try:
            sol, _, cert = profile.constrained_least_squares(
                obj, residual, -inf, inf, matrix, -limits - pad, np.finfo(float).max
            )
        except profile.NUMERIC_ERRORS as exc:
            reason = str(exc)
            continue
        gains = sol[: 2 * len(terms)].reshape(-1, 2)
        model = problem.model | {
            "decay": decay,
            "corrections": [
                term | {"direct_gain": float(a), "memory_gain": float(b)}
                for term, (a, b) in zip(terms, gains, strict=True)
            ],
        }
        curves = {}
        for k, e in problem.events.items():
            supplied = dict(zip(model["names"], e.signals.T, strict=True))
            y = forecast(model, e.time, e.target[0], supplied)
            atol = 2e-10 * max(1.0, problem.scale, float(np.max(abs(y))))
            if not np.allclose(
                y, offset[k] + columns[k] @ gains.ravel(), atol=atol, rtol=0
            ):
                raise ArithmeticError("Independent gains disagree with fitting design")
            curves[k] = y
        audits = protected._audit(problem, curves, endpoints, ranges, bounds)
        if protected._passed(audits):
            return {
                "status": "conditional_optimum" if pad == 0 else "interior_replay",
                "train_nmse": protected._loss(problem, curves),
                "model": model,
                "certificate": {
                    k: cert[k]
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
    problem: Problem,
    decay: float,
    terms,
    *,
    endpoints=(),
    ranges=(),
    contrast_bounds=(),
) -> dict:
    """Fit the independent gains at a fixed decay and audit whole-event curves."""
    if problem.model["kind"] != "scalar" or not np.isfinite(decay) or decay <= 0:
        raise ValueError("Expected a fixed scalar parent and positive memory decay")
    _check_terms(terms, problem.model["names"], initial_centers=problem.initial_centers)
    protected._validate(problem, endpoints, ranges)
    bounds = tuple(contrast_bounds)
    canceled = product._validate_bounds(problem, bounds)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _fit(
                problem, terms, float(decay), endpoints, ranges, bounds, canceled
            )
    except product.profile.NUMERIC_ERRORS as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return result | {"decay": float(decay)}
