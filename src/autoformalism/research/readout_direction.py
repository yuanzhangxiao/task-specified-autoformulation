"""Supplementary local direction evidence for fitted terminal readouts."""

from __future__ import annotations

from numbers import Real

import numpy as np

from autoformalism.research import staged_fitted_direction as direction
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.staged_fit_search import Search

SCOPE = (
    "Conditional first-order local response at fixed parameters, with the driver "
    "clamped and other supplied signals fixed. Assumes differentiability and "
    "nonnegative listed signals. Strict resolution is checked at training knots "
    "only. No finite-horizon guarantee or change to the frozen audit."
)


def _binding(e: Search, source: str, target: str, memories: list[str]) -> str:
    """Bind the claim to a unique positive delayed rule and its assigned states."""
    rules = [
        r
        for r in e.contract["directions"]
        if r["kind"] in {"memory", "delayed_action"}
        and r["driver"] == source
        and r["target"] == target
    ]
    if (
        len(rules) != 1
        or rules[0]["expected_sign"] != 1
        or rules[0]["readout"] != "output"
        or not rules[0].get("sign_basis")
        or rules[0].get("identification_limit")
    ):
        raise ValueError("No unique supported positive delayed output rule")
    requirement = rules[0]["id"]
    assigned = [
        a["memory_states"]
        for a in e.spec["evidence"]["assignments"]
        if a["requirement_id"] == requirement
    ]
    if (
        len(assigned) != 1
        or not memories
        or len(memories) != len(set(memories))
        or sorted(memories) != sorted(assigned[0])
        or not set(memories) <= set(e.graph["initializers"]) - {source, target}
    ):
        raise ValueError("Expected exactly the assigned differential memories")
    if (
        target not in e.names
        or e.graph["variable_types"][target] != "algebraic"
        or any(target in deps for deps in e.graph["sources"].values())
    ):
        raise ValueError("Expected a terminal algebraic output")
    return requirement


def _positive_sum(ca, node) -> bool:
    """Check the expression too, since piecewise terms can have constant slopes."""
    if node.is_symbolic():
        return True
    if node.is_constant():
        return 0 < float(node) < np.inf
    if node.is_op(ca.OP_ADD):
        return all(_positive_sum(ca, node.dep(j)) for j in (0, 1))
    if node.is_op(ca.OP_TWICE):
        return _positive_sum(ca, node.dep(0))
    if node.is_op(ca.OP_DIV) or node.is_op(ca.OP_MUL):
        for j in (1,) if node.is_op(ca.OP_DIV) else (0, 1):
            scale = node.dep(j)
            if scale.is_constant() and 0 < float(scale) < np.inf:
                return _positive_sum(ca, node.dep(1 - j))
    return False


def _terms(flow, p: np.ndarray, source: str, target: str, memories: list[str]) -> dict:
    """Extract each path's (dy/dx_j)(df_j/dsource) using the staged compiler."""
    ca = flow.ca
    x = ca.SX.sym("state", len(flow.states))
    u = ca.SX.sym("forcing", len(flow.forcings))
    z = ca.vertcat(x, u)
    names = flow.states + flow.forcings
    driver = z[names.index(source)]
    h = ca.SX.sym("duration")
    # At zero duration the RK4 step derivative is the exact vector field.
    field = ca.substitute(ca.jacobian(flow.step(x, p, u, u, h), h), h, 0)
    y = flow.observe(x, p, u)[flow.targets.index(target)]
    if ca.depends_on(y, driver):
        raise ValueError("Direct path to the readout")
    terms = {}
    for j, name in enumerate(flow.states):
        if name not in memories:
            if ca.depends_on(y, x[j]) and ca.depends_on(field[j], driver):
                raise ValueError("Competing unassigned first-order path")
            continue
        gain = ca.simplify(ca.jacobian(y, x[j]) * ca.jacobian(field[j], driver))
        weights = ca.simplify(ca.jacobian(gain, z))
        if not weights.is_constant() or not _positive_sum(ca, gain):
            raise ValueError(f"Unsupported or nonpositive first-order gain via {name}")
        bias = float(ca.substitute(gain, z, ca.SX.zeros(z.shape)))
        factors = {
            key: float(weights[k])
            for k, key in enumerate(names)
            if not weights[k].is_zero()
        }
        if not 0 <= bias < np.inf or not all(0 < w < np.inf for w in factors.values()):
            raise ValueError("Invalid affine coefficients")
        terms[name] = {"constant": bias, "weights": factors}
    return terms


def _measure(e: Search, rows: list, p: np.ndarray, terms: dict, scale: float) -> dict:
    """Check preconditions against free rollouts and recorded forcings only."""
    flow = solver._Rollout(e.graph, e.formula, e.names, e.substeps)
    records = [flow.record(row) for row in rows]
    samples = flow.run(records, p)
    signals = sorted({key for path in terms.values() for key in path["weights"]})
    minimum = dict.fromkeys(signals, np.inf)
    gains = []
    for row, (_, args), (_, states) in zip(rows, records, samples, strict=True):
        data = dict(
            zip(flow.states + flow.forcings, np.vstack((states, args[1])), strict=True)
        )
        for key in signals:
            minimum[key] = min(minimum[key], float(data[key].min()))
        gain = np.zeros(len(row.time))
        for path in terms.values():
            gain += path["constant"]
            for key, weight in path["weights"].items():
                gain += weight * data[key]
        gains.append(gain * scale * np.median(np.diff(row.time)))
    scaled = np.concatenate(gains)
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite scaled gain")
    return {
        "conditional_on_nonnegative": signals,
        "signal_minima": minimum,
        "samples": len(scaled),
        "min_scaled_gain": float(scaled.min()),
        "max_scaled_gain": float(scaled.max()),
    }


def check(
    engine: Search, params: dict, source: str, target: str, memories: list[str]
) -> dict:
    """Check a positive delayed readout without replacing frozen admission rules."""
    result = {
        "scope": SCOPE,
        "status": "unresolved",
        "source": source,
        "target": target,
        "detection": direction.DETECTION,
    }
    try:
        result["requirement_id"] = _binding(engine, source, target, memories)
        rows = solver._rows(engine.train, "train")
        scales = direction._scales(rows)
        if source not in scales or sorted(rows[0].targets) != engine.names:
            raise ValueError("Unsupported driver or training channels")
        if set(params) != set(engine.keys) or any(
            isinstance(v, bool) or not isinstance(v, Real) for v in params.values()
        ):
            raise ValueError("Expected complete numeric parameter vector")
        p = engine.vector(params)
        if not np.isfinite(p).all() or not np.array_equal(
            p[~engine.free], engine.start[~engine.free]
        ):
            raise ValueError("Invalid or changed fixed parameters")
        flow = solver._Rollout(engine.graph, engine.formula, engine.names, 1)
        if flow.parameters != engine.keys:
            raise ValueError("Parameter bindings changed")
        terms = _terms(flow, p, source, target, memories)
        result["terms_by_memory"] = terms
        result.update(_measure(engine, rows, p, terms, scales[source] / scales[target]))
        if any(v < 0 for v in result["signal_minima"].values()):
            raise ValueError("A training signal violates the nonnegative precondition")
        if result["min_scaled_gain"] <= direction.DETECTION:
            raise ValueError("Gain below detection threshold at a training knot")
    except (ArithmeticError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return result | {"reason": str(error)}
    return result | {"status": "pass", "reason": "Conditional positive local gain"}
