"""Conditional amplitude exclusion at one fixed time and two free input gains."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.research import response_area
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.construction_parameter_audit import (
    _affine,
    _names,
    _NonAffine,
)
from autoformalism.research.fitting_input_support import _zero
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.structural_span import Family


def _eligible(engine, proposal: dict, driver: str) -> bool:
    """Require a zero-start input filter and gains that vanish without forcing."""
    gains = set(proposal["gains"])
    rate = proposal["rate_parameter"]
    f = Family(engine.spec, engine.names)
    if (
        len(gains) != 2
        or len(proposal["gains"]) != 2
        or gains != set(proposal["target_gains"])
        or not gains <= set(f.parameters) - {rate}
        or driver not in f.forcing
        or any(_names(v) & gains for v in f.initial.values())
    ):
        return False
    states = [k for k, tree in f.equations.items() if rate in _names(tree)]
    if len(states) != 1:
        return False
    state = states[0]
    if state not in f.initial or not _zero(f.initial[state], set()):
        return False
    fixed = set(f.parameters) - gains
    if set(_affine(f.equations[state], fixed)) != {state, driver}:
        return False
    # The filter is independent of gains. Every other state, each readout
    # and every RK4 stage is jointly affine by induction.
    for tree in f.equations.values():
        terms = _affine(tree, fixed | set(f.forcing) | {state})
        if any(not _zero(terms[g], {driver, state}) for g in gains & terms.keys()):
            return False
    return True


def _bound(values: np.ndarray, limit: float) -> dict | None:
    """Map the upstream rectangle to a downstream interval, including intercepts.

    Columns are values at zero gains and the two unit increments. For
    normalized features (area, upstream amplitude, downstream amplitude),
    the last row is an affine combination of the first two rows.
    """
    slopes = values[:2, 1:]
    if not np.isfinite(values).all() or not 0 <= limit <= response_area.CEILING:
        return None
    largest, smallest = np.linalg.svd(slopes, compute_uv=False)
    if smallest <= 1e-5 * max(1.0, largest):
        return None
    coeff = np.linalg.solve(slopes.T, values[2, 1:])
    offset = float(values[2, 0] - coeff @ values[:2, 0])
    peak = POLICY["max_relative_peak_error"]
    center = float(offset + coeff.sum())
    cap = center + abs(coeff[1]) * peak
    upper = float(cap + abs(coeff[0]) * response_area.CEILING)
    protected = float(cap + abs(coeff[0]) * limit)
    if not np.isfinite([upper, protected]).all():
        return None
    return {
        "weights": coeff.tolist(),
        "intercept": offset,
        "condition": float(largest / smallest),
        "upper": upper,
        "protected_upper": protected,
    }


def assess(
    engine, proposal: dict, comparison: dict, area: response_area.Area, tau: float
) -> dict | None:
    """Exclude only this rate and fixed downstream coefficients on both replay grids."""
    driver = comparison["driver"]
    if not 0 < tau < math.inf or len(engine.names) != 2:
        return None
    j = area.channel
    rows = {r.trajectory_id: r for r in engine.rows}
    on, off = (rows[comparison[k]] for k in ("on", "off"))
    if (
        engine.names[j] != comparison["target"]
        or any(off.inputs[driver])
        or on.time != off.time
        or not any(on.inputs[driver])
    ):
        return None
    start = comparison["start"]
    observed = np.array(
        [np.subtract(on.targets[k], off.targets[k]) for k in engine.names]
    )
    top = start + np.argmax(abs(observed[j, start:]))
    end = start + np.argmax(abs(observed[1 - j, start:]))
    if (
        area.samples != slice(start, end + 1)
        or not area.observed
        or not observed[j, top]
        or not observed[1 - j, end]
    ):
        return None
    grids = []
    params = proposal["parameters"] | {proposal["rate_parameter"]: -math.log(tau)}
    try:
        if not _eligible(engine, proposal, driver):
            return None
        a, b = proposal["gains"]
        for steps in solver.replay_grid(engine.substeps):
            model = solver._Rollout(engine.graph, engine.formula, engine.names, steps)
            records = [model.record(r) for r in (on, off)]
            columns = []
            for x, y in [(0, 0), (1, 0), (0, 1)]:
                p = params | {a: x, b: y}
                (v, _), (w, _) = model.run(records, [p[k] for k in model.parameters])
                signal = v - w
                columns.append(
                    [
                        area.weights @ signal[j, area.samples] / area.observed,
                        signal[j, top] / observed[j, top],
                        signal[1 - j, end] / observed[1 - j, end],
                    ]
                )
            matrix = np.array(columns).T
            matrix[:, 1:] -= matrix[:, :1]
            result = _bound(matrix, area.limit)
            if result is None:
                return None
            grids.append({"steps": steps, **result})
    except (_NonAffine, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        return None
    upper = max(g["upper"] for g in grids)
    if abs(grids[0]["upper"] - grids[1]["upper"]) > 1e-5:
        return None
    required = 1 - POLICY["max_relative_peak_error"]
    return {
        "time_constant": float(tau),
        "upper": upper,
        "protected_upper": max(g["protected_upper"] for g in grids),
        "required": required,
        "excluded": upper + 1e-5 < required,
        "grids": grids,
    }
