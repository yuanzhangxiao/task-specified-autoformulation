"""First local response of fitted staged equations through their assigned memories."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from autoformalism.rebuttal.mechanism_functional import Rule
from autoformalism.research import trajectory_function_fitting as rollout
from autoformalism.research.fitted_direction_audit import DETECTION
from autoformalism.staged_topology import content_hash

SCOPE = (
    "Leading local step sensitivity at the frozen parameter vector, with initial "
    "values and other supplied signals fixed. A generated differential driver is "
    "clamped. Delayed rules count only paths traversing an assigned differential "
    "memory. Certification requires a constant nonzero shortest-path gain. "
    "The test does not establish finite-horizon accuracy or a physiological effect."
)


@dataclass
class Transfer:
    """Order and coefficient of the first structurally possible response."""

    order: int | None
    gain: float | None
    reason: str


def _coefficient(order, value):
    import casadi as ca

    value = ca.simplify(value)
    if not value.is_constant():
        return Transfer(order, None, "The leading gain depends on the operating point.")
    gain = float(value)
    if not isfinite(gain):
        return Transfer(order, None, "The leading gain is nonfinite.")
    if not gain:
        return Transfer(order, 0.0, "The shortest-path contributions cancel.")
    return Transfer(order, gain, "Constant leading gain from the fitted equations.")


def _first_gain(a, b, c, d, memories: set[int]) -> Transfer:
    """Sum all shortest path products, tracking whether any assigned state was crossed.

    Each differential equation adds one time derivative. Algebraic propagation was
    already substituted by the compiler. Along a shortest path the lower-order
    sensitivities vanish, so derivatives of Jacobian factors cannot contribute at
    this order. Following a cancellation would require a different, higher-order test.
    """
    if not memories and not d.is_zero():
        return _coefficient(0, d)
    size = a.size1()
    frontier = {(s, s in memories): b[s] for s in range(size) if not b[s].is_zero()}
    visited = set(frontier)
    order = 1
    while frontier:
        products = [
            c[s] * value
            for (s, reached), value in frontier.items()
            if (reached or not memories) and not c[s].is_zero()
        ]
        if products:
            return _coefficient(order, sum(products))
        next_nodes = defaultdict(list)
        for (s, reached), value in frontier.items():
            for t in range(size):
                key = (t, reached or t in memories)
                if key not in visited and not a[t, s].is_zero():
                    next_nodes[key].append(a[t, s] * value)
        frontier = {key: sum(terms) for key, terms in next_nodes.items()}
        visited.update(frontier)
        order += 1
    return Transfer(None, None, "No effective local response path.")


class _Linearization:
    """Use the production staged compiler for all algebraic substitutions and rates."""

    def __init__(self, graph, formula, fit, targets):
        import casadi as ca

        normalized = rollout.validate_formula(graph, formula)
        if (
            fit["status"] != "fitted"
            or fit["graph_sha256"] != content_hash(graph)
            or fit["formula_sha256"] != content_hash(normalized)
            or set(fit["parameters"]) != set(normalized["parameters"])
        ):
            raise ValueError(
                "Require the verified fitted vector for this graph and formula"
            )
        model = rollout._Rollout(graph, normalized, targets, 1)
        self.states, self.forcings, self.targets = model.states, model.forcings, targets
        x = ca.SX.sym("state", len(self.states))
        u = ca.SX.sym("forcing", len(self.forcings))
        p = [fit["parameters"][k] for k in model.parameters]
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite fitted parameter")
        h = ca.SX.sym("duration")
        # d RK4(x, h) / dh at zero equals the exact continuous vector field.
        step = model.step(x, p, u, u, h)
        rhs = ca.substitute(ca.jacobian(step, h), h, 0)
        observation = model.observe(x, p, u)
        self.a, self.b = ca.jacobian(rhs, x), ca.jacobian(rhs, u)
        self.c, self.d = ca.jacobian(observation, x), ca.jacobian(observation, u)

    def transfer(self, source, target, memories) -> Transfer:
        j = self.targets.index(target)
        if source in self.states:
            i = self.states.index(source)
            free = [s for s in range(len(self.states)) if s != i]
            a, b = self.a[free, free], self.a[free, i]
            c, d = self.c[j, free], self.c[j, i]
        elif source in self.forcings:
            free = list(range(len(self.states)))
            i = self.forcings.index(source)
            a, b, c, d = self.a, self.b[:, i], self.c[j, :], self.d[j, i]
        else:
            return Transfer(None, None, "Driver is absent or its clamp is unsupported.")
        memory_indices = {free.index(self.states.index(n)) for n in memories}
        return _first_gain(a, b, c, d, memory_indices)


def _scales(training):
    row = training[0]
    scales = {
        k: max(
            float(np.std(np.concatenate([getattr(r, role)[k] for r in training]))), 1e-6
        )
        for role in ("targets", "inputs", "auxiliaries")
        for k in getattr(row, role)
    }
    if not all(isfinite(s) for s in scales.values()):
        raise ValueError("Nonfinite training direction scale")
    return scales


def _measured(transfer, scale, dt):
    magnitude = None
    if transfer.gain is not None and transfer.order is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            magnitude = float(transfer.gain * scale * np.power(dt, transfer.order))
    return {
        "derivative_order": transfer.order,
        "gain": transfer.gain,
        "scaled_gain": magnitude
        if magnitude is not None and isfinite(magnitude)
        else None,
    }


def _finding(model, record, training, scales, assigned, tolerance):
    rule = Rule.model_validate(
        {k: v for k, v in record.items() if k in Rule.model_fields}
    )
    result = record | {"source": rule.driver, "status": "unresolved", "witness": None}
    if not rule.expected_sign or not rule.sign_basis or rule.kind == "thermal_balance":
        return result | {"reason": "No reviewed signed scalar direction."}
    if (
        rule.target not in model.targets
        or rule.driver not in scales
        or rule.target == rule.driver
        or rule.readout != "output"
    ):
        return result | {"reason": "Unsupported endpoints or readout."}
    memories = []
    if rule.kind in {"memory", "delayed_action"}:
        memories = assigned.get(rule.id, [])
        if not memories or not set(memories) <= set(model.states) - {
            rule.driver,
            rule.target,
        }:
            return result | {"reason": "No supported assigned differential memory."}
    total = model.transfer(rule.driver, rule.target, ())
    path = model.transfer(rule.driver, rule.target, memories) if memories else total
    counts = dict.fromkeys(("pass", "fail", "unresolved"), 0)
    witnesses = {}
    scale = scales[rule.driver] / scales[rule.target]
    for row in training:
        dt = float(np.median(np.diff(row.time)))
        measured = _measured(path, scale, dt)
        scaled = measured["scaled_gain"]
        status = "unresolved"
        if scaled is not None and abs(scaled) > tolerance:
            status = "pass" if rule.expected_sign * scaled > 0 else "fail"
        counts[status] += len(row.time)
        if status not in witnesses:
            witnesses[status] = measured | {
                "event": row.trajectory_id,
                "time": row.time[0],
                "sample_index": 0,
                "source_scale": scales[rule.driver],
                "target_scale": scales[rule.target],
                "time_scale": dt,
                "detection_tolerance": tolerance,
                "total_response": _measured(total, scale, dt),
            }
    status = next(s for s in ("fail", "unresolved", "pass") if counts[s])
    result.update(
        status=status,
        witness=witnesses[status],
        knot_counts=counts,
        assigned_memories=memories,
        reason=path.reason,
    )
    if (
        path.gain
        and status == "unresolved"
        and result["witness"]["scaled_gain"] is None
    ):
        result["reason"] = "Nonfinite dimensionless response."
    elif path.gain and status == "unresolved":
        result["reason"] = (
            "The leading response is below the scaled detection threshold."
        )
    if status == "pass" and rule.identification_limit:
        result.update(status="unresolved", reason=rule.identification_limit)
    return result


def audit_staged_directions(
    graph: dict,
    formula: dict,
    fit_result: dict,
    rows: list,
    rules: list[dict],
    assigned_memories: list[dict],
    *,
    detection_tolerance: float = DETECTION,
) -> dict:
    """Assess frozen staged equations using signed public rules and training scales."""
    if not isfinite(detection_tolerance) or detection_tolerance <= 0:
        raise ValueError("Expected positive finite resolution")
    training = sorted(rollout._rows(rows, "train"), key=lambda r: r.trajectory_id)
    targets = sorted(training[0].targets)
    model = _Linearization(graph, formula, fit_result, targets)
    scales = _scales(training)
    assignments = {r["requirement_id"]: r["memory_states"] for r in assigned_memories}
    if len(assignments) != len(assigned_memories) or len(
        {r["id"] for r in rules}
    ) != len(rules):
        raise ValueError("Duplicate directional rule or assignment")
    findings = [
        _finding(model, r, training, scales, assignments, detection_tolerance)
        for r in rules
    ]
    signed = {
        r["id"]
        for r in rules
        if r.get("expected_sign") and r["kind"] != "thermal_balance"
    }
    statuses = {f["status"] for f in findings if f["id"] in signed}
    return {
        "scope": SCOPE,
        "status": "fail"
        if "fail" in statuses
        else ("pass" if statuses == {"pass"} else "unresolved"),
        "training_events": [r.trajectory_id for r in training],
        "findings": findings,
        "signed_rule_ids": sorted(signed),
        "detection_tolerance": detection_tolerance,
    }


def meal_effects(entry: dict, training: list, original: list, rule: dict) -> dict:
    """Remove each active recorded meal and replay with the same initial information."""
    source, target = rule["source"], rule["target"]
    fit = entry["fit"]
    names = sorted(fit["scales"])
    target_index = names.index(target)
    scales = np.array([fit["scales"][n] for n in names])
    models = [
        rollout._Rollout(entry["graph"], entry["formula"], names, n)
        for n in rollout.replay_grid(fit.get("rk4_substeps", 2))
    ]
    params = [fit["parameters"][n] for n in models[0].parameters]
    ref = {r["trajectory_id"]: r["predicted"][target] for r in original}
    effects = {}
    for event in rollout._rows(training, "train"):
        values = event.inputs[source]
        if values[0] != 0 or min(values) < 0 or max(values) == 0:
            continue
        key = event.trajectory_id
        zero = event.model_copy(
            update={"inputs": event.inputs | {source: [0.0] * len(values)}}
        )
        record = {
            "dose_g": float(np.trapezoid(values, event.time)),
            "status": "unresolved",
        }
        effects[key] = record
        try:
            pairs = [m.run([m.record(event), m.record(zero)], params) for m in models]
        except ArithmeticError as exc:
            record["reason"] = str(exc)
            continue
        coarse_base, coarse_zero = (y for y, _ in pairs[0])
        base, without = (y for y, _ in pairs[1])
        if not np.allclose(base[target_index], ref[key], rtol=1e-10, atol=1e-10):
            raise ValueError("Recorded-schedule forecast changed during paired replay")
        delta = base[target_index] - without[target_index]
        coarse_delta = coarse_base[target_index] - coarse_zero[target_index]
        gap = float(np.max(np.abs(delta - coarse_delta)))
        peak = float(np.max(np.abs(delta)))
        record["maximum_effect_grid_difference"] = gap
        if np.max(
            np.abs((coarse_zero - without) / scales[:, None])
        ) > 0.01 or gap > max(0.01 * peak, 1e-8 * scales[target_index]):
            record["reason"] = (
                "Grid refinement did not reproduce the conditional effect"
            )
            continue
        offsets = entry.get("evidence", {}).get("offsets", {})
        if offsets:
            record["minimum_counterfactual_component"] = min(
                float(np.min(y[names.index(n)] - np.asarray(zero.auxiliaries[u])))
                for n, u in offsets.items()
                for y in (coarse_zero, without)
            )
        record.update(
            status="scored",
            terminal_delta=float(delta[-1]),
            peak_delta=float(delta.max()),
            minimum_delta=float(delta.min()),
            peak_abs_delta=peak,
            counterfactual_domain_passed=all(
                min(
                    np.min(coarse_zero[names.index(t)]), np.min(without[names.index(t)])
                )
                >= -1e-10
                for t in fit["constrained_targets"]
            ),
        )
    return effects
