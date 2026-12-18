"""Protect verified model responses during all-parameter training continuations.

A signed local derivative and the result of removing an input are separate
hypotheses. Only an isolated leading term can receive a coefficient bound.
The removal guard instead replays the entire graph, including indirect paths.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator

import numpy as np

from autoformalism.research import decay_revision
from autoformalism.research import staged_fitted_direction as local
from autoformalism.research.discovery_checks import directed_peak
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.staged_fit_search import Search
from autoformalism.research.structural_span import Family

# Development sensitivity test. Preserve at least this fraction of each
# previously verified conditional peak. It is not an observed causal effect.
KEEP = 1 - POLICY["max_relative_peak_error"]
RESERVE = 1e-3


def _summands(node: ast.expr) -> Iterator[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        yield from _summands(node.left)
        yield from _summands(node.right)
    else:
        yield node


def _direct(family: Family, driver: str, target: str) -> str | None:
    """Certify d(RHS)/d(input) = one exclusive, untransformed parameter."""
    if target not in family.rules:
        return None
    tree = family.equations[target]
    symbols = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
    if symbols.count(driver) != 1 or set(symbols).intersection(family.algebraic):
        return None
    for gain, (name, term) in decay_revision._terms(family, driver).items():
        if name != target or term not in _summands(tree):
            continue
        for p, u in ((term.left, term.right), (term.right, term.left)):
            if not isinstance(p, ast.Name) or p.id != gain:
                continue
            match u:
                case ast.BinOp(raw, ast.Sub(), ast.Constant(0)):
                    u = raw
            if isinstance(u, ast.Name) and u.id == driver:
                return gain
    return None


def _directions(engine: Search, ref: dict) -> Iterator[dict]:
    """Only carry forward successful, reviewed input-to-output local rules."""
    audit = ref["audit"]["features"].get("direction_check", {})
    declared = engine.contract.get("directions", [])
    findings = audit.get("findings", [])
    seen = set()
    for claim in declared:
        if (
            claim["kind"] != "causal_response"
            or claim.get("readout") != "output"
            or claim["driver"] not in engine.contract["external_inputs"]
            or claim["target"] not in engine.names
        ):
            continue
        matches = [r for r in findings if r["id"] == claim["id"]]
        if len(matches) != 1 or claim["id"] in seen:
            raise ValueError("Ambiguous intervention direction")
        seen.add(claim["id"])
        rule = matches[0]
        if rule["status"] != "pass":
            continue
        sign = claim.get("expected_sign")
        basis = claim.get("sign_basis")
        if (
            any(rule.get(k) != v for k, v in claim.items())
            or type(sign) is not int
            or sign not in (-1, 1)
            or type(rule.get("expected_sign")) is not int
            or not isinstance(basis, str)
            or not basis.strip()
            or claim.get("source") != claim["driver"]
        ):
            raise ValueError("Unverified intervention direction")
        yield rule


def bounds(engine: Search, ref: dict) -> dict:
    """Bound only certified direct gains under the current direction assumptions."""
    family = Family(engine.spec, engine.names)
    dt = min(float(np.median(np.diff(r.time))) for r in engine.rows)
    scales = local._scales(engine.rows)
    limits = {}
    for rule in _directions(engine, ref):
        driver, target = rule["driver"], rule["target"]
        name = _direct(family, driver, target)
        if name is None or not engine.free[engine.keys.index(name)]:
            continue
        witness = rule["witness"]
        gain = ref["fit"]["parameters"][name]
        sign = rule["expected_sign"]
        if (
            witness["derivative_order"] != 1
            or witness["gain"] != gain
            or sign * gain <= 0
            or name in limits
        ):
            raise ValueError("Ambiguous or inconsistent direct response")
        threshold = (
            witness["detection_tolerance"] * scales[target] / (dt * scales[driver])
        )
        limits[name] = {
            "driver": driver,
            "target": target,
            "sign": sign,
            "basis": rule["sign_basis"],
            "minimum": min(abs(gain), 2 * threshold),
        }
    return limits


def _effects(engine: Search, ref: dict) -> Iterator[tuple[str, str, int, dict]]:
    """Use signed removal checks with the other signals fixed."""
    features = ref["audit"]["features"]
    for rule in _directions(engine, ref):
        driver, target = rule["driver"], rule["target"]
        # The public audit keys removals by driver, so fail closed if aliasing.
        if (
            sum(
                r["kind"] == "causal_response" and r["driver"] == driver
                for r in engine.contract["directions"]
            )
            != 1
        ):
            raise ValueError("Ambiguous removal target")
        records = features.get("remove_" + driver)
        if not records:
            raise ValueError("Unverified removal reference")
        yield driver, target, rule["expected_sign"], records


class Removals:
    """Append zero-input controls to the solver with zero data-fitting weight."""

    def __init__(self, engine: Search, ref: dict):
        self.rows = []
        self.pairs = []
        for driver, target, sign, records in _effects(engine, ref):
            j = engine.names.index(target)
            ids = set()
            for i, row in enumerate(engine.rows):
                u = row.inputs[driver]
                if u[0] != 0 or min(u) < 0 or max(u) == 0:
                    continue
                ids.add(row.trajectory_id)
                record = records.get(row.trajectory_id, {})
                peak = directed_peak(record, sign)
                if (
                    record.get("status") != "scored"
                    or not record.get("counterfactual_domain_passed")
                    or peak <= 0
                ):
                    raise ValueError("Unverified removal reference")
                height = peak / engine.scale[j]
                self.pairs.append((j, i, sign, height))
                inputs = row.inputs | {driver: [0.0] * len(u)}
                self.rows.append(row.model_copy(update={"inputs": inputs}))
            if not ids or ids != records.keys():
                raise ValueError("Inconsistent removal schedule coverage")

    def guards(self, outputs: list[np.ndarray]) -> tuple[np.ndarray, ...]:
        """Differentiate the active signed peak, with earliest-knot tie breaking."""
        slacks = []
        for (j, i, sign, height), off in zip(
            self.pairs, outputs[len(outputs) - len(self.rows) :], strict=True
        ):
            delta = sign * (outputs[i][j] - off[j])
            slack = delta[np.argmax(delta[:, 0])] / height
            slack[0] -= KEEP + RESERVE
            slacks.append(slack)
        return tuple(slacks)


def losses(engine: Search, ref: dict, trial: dict) -> list[str]:
    """Recheck each retained fraction on independent finer-grid simulations."""
    lost = []
    for driver, target, sign, records in _effects(engine, ref):
        checked = trial["audit"]["features"].get("remove_" + driver, {})
        for key, before in records.items():
            after = checked.get(key, {})
            floor = KEEP * directed_peak(before, sign)
            if (
                after.get("status") != "scored"
                or not after.get("counterfactual_domain_passed")
                or not directed_peak(after, sign) >= floor > 0
            ):
                lost.append(f"removal/{driver}/{target}/{key}")
    return lost
