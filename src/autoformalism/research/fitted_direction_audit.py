"""Conditional local direction of fitted cold models on public training schedules."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from autoformalism.rebuttal.mechanism_functional import Rule, Settings
from autoformalism.research import freeze_candidates as equations
from autoformalism.research.pathway_public_contract import CONFIGS
from autoformalism.research.phase_c_inputs import rename_channels

SCOPE = (
    "Leading local step response of the fitted equations at public training knots, "
    "holding other supplied channels fixed. A continuous unit-slope ramp has the "
    "same leading sensitivity one time-derivative order later. Generated drivers "
    "are clamped in model "
    "coordinates. A delayed rule probes the component through its assigned memory. "
    "This test does not identify a whole-system intervention effect."
)
DETECTION = Settings().detection_tolerance


def load_direction_rules(contract: dict) -> list[dict]:
    """Bind the earlier independent functional rubric to current public statements."""
    profile = contract["reviewed_profile"]
    benchmark = (
        contract["benchmark_id"].removesuffix("_rates_v1").removesuffix("_reset_v1")
    )
    if profile.replace("phase_b_", "phase_c_", 1) != benchmark:
        raise ValueError("Reviewed direction profile differs from the public release")
    raw = (CONFIGS / "mechanism_functional_v1.json").read_bytes()
    registry = json.loads(raw)
    records = registry["cells"].get(profile, {}).get("mechanisms", [])
    requirements = {r["id"]: r["text"].rstrip(".") for r in contract["requirements"]}
    paths = {
        (r["requirement_id"], r["source"], r["target"])
        for r in contract["required_paths"]
    }
    result = []
    for record in rename_channels(records):
        rule = Rule.model_validate(record)
        if requirements.get(rule.id) != rule.public_requirement.rstrip("."):
            raise ValueError("Reviewed direction requirement differs from public text")
        if rule.driver and (rule.id, rule.driver, rule.target) not in paths:
            raise ValueError("Reviewed direction endpoints differ from the public path")
        result.append(
            record
            | {
                "source": rule.driver,
                "reviewed_profile": profile,
                "rubric_protocol": registry["protocol"],
                "rubric_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return result


def _realization(model: dict, rows: list[dict]) -> tuple:
    """Validate the public training boundary before compiling the fitted equations."""
    targets, supplied = equations._inventory(rows)
    if (
        not model["fitted"]
        or model["targets"] != targets
        or model["supplied"] != supplied
        or set(model["terms"]) != set(targets)
    ):
        raise ValueError("Expected a matching fitted public model and training rows")
    states = list(targets)
    memory = model["memory"]
    if memory:
        if (
            memory["name"] in states + supplied
            or memory["driver"] not in states + supplied
            or memory["tau"] <= 0
            or not np.isfinite([memory["center"], memory["tau"]]).all()
        ):
            raise ValueError("Invalid fitted memory")
        states.append(memory["name"])
    arity = {
        "constant": 0,
        "level": 1,
        "contrast": 2,
        "increment": 1,
        "square": 1,
        "product": 2,
    }
    for terms in model["terms"].values():
        for term in terms:
            kind, names = term["kind"], term["channels"]
            allowed = (
                supplied
                if kind in {"increment", "square", "product"}
                else (states + supplied)
            )
            if (
                arity.get(kind) != len(names)
                or not set(names) <= set(allowed)
                or not np.isfinite(term["coefficient"])
            ):
                raise ValueError("Invalid fitted cold equation term")
    return equations._matrices(model, equations._coefs(model))


def _gains(
    model: dict,
    matrices: tuple,
    rule: Rule,
    forcing: np.ndarray,
    memory_index: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute step-response derivatives analytically in the compiler's x=y-Hu chart.

    If a memory is assigned, propagate components that have visited it separately.
    The complementary system has that coordinate clamped to zero perturbation,
    so a parallel, faster direct path cannot certify the memory contribution.
    """
    a, b, shift = matrices[:3]
    n, points = len(a), len(forcing)
    supplied, targets = model["supplied"], model["targets"]
    target = targets.index(rule.target)
    delta = np.zeros((n, points))
    feedthrough = np.zeros(n)
    held = set()
    if rule.driver in targets:
        i = targets.index(rule.driver)
        held.add(i)
        delta[:] = a[:, i, None]
    else:
        i = supplied.index(rule.driver)
        delta[:] = b[:, i + 1, None]
        feedthrough = shift[:, i]
        for state, left, right, gain in matrices[3] if len(matrices) == 4 else ():
            if i == left:
                delta[state] += gain * forcing[:, right]
            if i == right:
                delta[state] += gain * forcing[:, left]
    balance = rule.readout == "balance_rate"
    if balance:
        held.add(target)
        # Holding the measured y fixed also removes its instantaneous shift H du.
        delta -= a[:, target, None] * feedthrough[target]
    free = sorted(set(range(n)) - held)
    system = a[np.ix_(free, free)]
    readout = a[target, free] if balance else np.eye(n)[target, free]
    direct = delta[target] if balance else np.full(points, feedthrough[target])
    total = [direct]
    mediated = [np.zeros(points)]
    vector = delta[free].copy()
    if memory_index is None:
        for _ in free:
            total.append(readout @ vector)
            vector = system @ vector
        values = np.asarray(total)
        return values, values
    index = free.index(memory_index)
    through = np.zeros_like(vector)
    through[index] = vector[index]
    vector[index] = 0
    # The difference of the full and clamped transfers has degree at most 2n-1.
    for _ in range(2 * len(free) - 1):
        delayed = readout @ through
        mediated.append(delayed)
        total.append(delayed + readout @ vector)
        through = system @ through
        vector = system @ vector
        through[index] += vector[index]
        vector[index] = 0
    return np.asarray(total), np.asarray(mediated)


def _leading(coefficients: np.ndarray, scaling: np.ndarray) -> tuple:
    """Take the first nonzero order per knot, preserving sub-resolution directions."""
    active = coefficients != 0
    order = np.argmax(active, axis=0)
    gain = coefficients[order, np.arange(len(order))]
    return np.where(active.any(axis=0), order, -1), gain, gain * scaling[order]


def _evidence(leading: tuple, sample: int) -> dict:
    order, raw, scaled = leading
    return {
        "derivative_order": int(order[sample]) if order[sample] >= 0 else None,
        "gain": float(raw[sample]),
        "scaled_gain": float(scaled[sample]),
    }


def _audit_rule(
    model: dict,
    rows: list[dict],
    scales: dict,
    matrices: tuple,
    record: dict,
    tolerance: float,
) -> dict:
    """Compare the effective leading response with the reviewed conditional sign."""
    rule = Rule.model_validate(
        {k: v for k, v in record.items() if k in Rule.model_fields}
    )
    result = record | {
        "source": rule.driver,
        "target": rule.target,
        "expected_sign": rule.expected_sign,
        "status": "unresolved",
        "witness": None,
    }
    if rule.kind == "thermal_balance" or not rule.expected_sign or not rule.sign_basis:
        return result | {"reason": "No reviewed signed scalar response for this rule."}
    if rule.target not in model["targets"] or rule.driver not in scales:
        return result | {"reason": "Unsupported public response endpoint."}
    if rule.target == rule.driver:
        return result | {"reason": "Source and target coincide in this clamp."}
    generated = rule.driver in model["targets"]
    result["driver_mode"] = "generated_state_clamp" if generated else "supplied_input"
    memory_index = None
    if rule.kind in {"delayed_action", "memory"}:
        memory = model["memory"]
        paths = [
            r["path"]
            for r in model.get("pathway_routes", [])
            if r["requirement_id"] == rule.id
            and r["path"]
            and (r["path"][0], r["path"][-1]) == (rule.driver, rule.target)
        ]
        if not memory or not any(memory["name"] in p[1:-1] for p in paths):
            return result | {"reason": "No assigned intermediate memory for this rule."}
        memory_index = len(model["targets"])
        result["assigned_memory"] = memory["name"]

    counts = dict.fromkeys(("pass", "fail", "unresolved", "inactive"), 0)
    witnesses = {}
    for row in rows:
        time = np.asarray(row["time"], dtype=float)
        forcing = equations.scalar._signals(row["supplied"], model["supplied"], time)
        dt = float(np.median(np.diff(time)))
        with np.errstate(over="raise", invalid="raise"):
            total, assessed = _gains(model, matrices, rule, forcing, memory_index)
            powers = np.arange(len(assessed)) + int(rule.readout == "balance_rate")
            scaling = scales[rule.driver] / scales[rule.target] * dt**powers
            leading = _leading(assessed, scaling)
            aggregate = _leading(total, scaling)
        signed = rule.expected_sign * leading[2]
        masks = {
            "pass": signed > tolerance,
            "fail": signed < -tolerance,
            "unresolved": (leading[0] >= 0) & (np.abs(signed) <= tolerance),
            "inactive": leading[0] < 0,
        }
        for status, mask in masks.items():
            counts[status] += int(mask.sum())
            if not mask.any() or status in witnesses:
                continue
            k = int(np.flatnonzero(mask)[0])
            witnesses[status] = {
                "event": row["id"],
                "sample_index": k,
                "time": float(time[k]),
                **_evidence(leading, k),
                "total_response": _evidence(aggregate, k),
                "source_scale": scales[rule.driver],
                "target_scale": scales[rule.target],
                "time_scale": dt,
                "detection_tolerance": tolerance,
            }
    status = next(s for s in ("fail", "unresolved", "pass", "inactive") if counts[s])
    reasons = {
        "fail": "A resolved local effect opposes the reviewed sign.",
        "unresolved": "The leading nonzero effect is below numerical resolution.",
        "pass": "All resolved active leading responses have the reviewed sign.",
        "inactive": "No effective local response at the sampled operating points.",
    }
    result.update(
        status="unresolved" if status == "inactive" else status,
        reason=reasons[status],
        witness=witnesses[status],
        knot_counts=counts,
    )
    if rule.identification_limit and result["status"] == "pass":
        result.update(status="unresolved", reason=rule.identification_limit)
    return result


def direction_scales(fitting: list[dict]) -> dict[str, float]:
    """Calculate reusable channel scales from whole public fitting events."""
    equations._inventory(fitting)
    rows = sorted(fitting, key=lambda r: r["id"])
    return {
        name: max(float(np.std(np.concatenate([r[role][name] for r in rows]))), 1e-6)
        for role in ("targets", "supplied")
        for name in rows[0][role]
    }


def audit_directions(
    model: dict,
    rows: list[dict],
    rules: list[dict],
    *,
    detection_tolerance: float = DETECTION,
    scales: dict[str, float] | None = None,
) -> dict:
    """Evaluate signed rules independently on every knot of unique training events.

    The threshold applies after training-SD and median-knot-spacing normalization.
    Measured target histories enter only the scales, never the response dynamics.
    Inactive knots supply no evidence. A resolved adverse knot is sufficient to fail.
    """
    if not np.isfinite(detection_tolerance) or detection_tolerance <= 0:
        raise ValueError("Detection tolerance must be positive and finite")
    matrices = _realization(model, rows)
    rows = sorted(rows, key=lambda r: r["id"])
    if scales is None:
        scales = direction_scales(rows)
    if set(scales) != set(model["targets"] + model["supplied"]) or any(
        not np.isfinite(value) or value <= 0 for value in scales.values()
    ):
        raise ValueError("Expected one finite positive direction scale per channel")
    if len({r["id"] for r in rules}) != len(rules):
        raise ValueError("Duplicate direction rule identifier")
    findings = []
    for rule in rules:
        try:
            finding = _audit_rule(
                model, rows, scales, matrices, rule, detection_tolerance
            )
        except FloatingPointError:
            finding = rule | {
                "source": rule.get("driver"),
                "status": "unresolved",
                "witness": None,
                "reason": "Nonfinite local response or scaling.",
            }
        findings.append(finding)
    signed = {
        r["id"]
        for r in findings
        if r["kind"] != "thermal_balance" and r.get("expected_sign")
    }
    statuses = {r["status"] for r in findings if r["id"] in signed}
    return {
        "status": "fail"
        if "fail" in statuses
        else ("pass" if statuses == {"pass"} else "unresolved"),
        "scope": SCOPE,
        "detection_tolerance": detection_tolerance,
        "signed_rule_ids": sorted(signed),
        "unsigned_rule_ids": sorted(r["id"] for r in findings if r["id"] not in signed),
        "training_events": [r["id"] for r in rows],
        "findings": findings,
    }
