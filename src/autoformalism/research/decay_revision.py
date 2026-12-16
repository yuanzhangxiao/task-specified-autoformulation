"""Separate the response time of one external input in a proved cascade.

The caller supplies the conflict and the fitted parent. This module changes
one pathway without selecting a new fit or inferring a biological mechanism.
"""

from __future__ import annotations

import ast
import math
from collections import Counter
from copy import deepcopy

from autoformalism.research import discovery_checks
from autoformalism.research.construction_parameter_audit import (
    _affine,
    _names,
    _NonAffine,
    _tidy,
)
from autoformalism.research.decay_structure import recognize
from autoformalism.research.fitting_input_support import _zero
from autoformalism.research.structural_span import Family
from autoformalism.research.trajectory_function_fitting import validate_formula


def _terms(family: Family, driver: str) -> dict[str, tuple[str, ast.BinOp]]:
    """Find unique bare gains on zero-centered driver terms across the graph.

    A repeated symbol, including one used in an initializer, stays fixed.
    The full affine test below also rejects nonlinear contexts of these terms.
    """
    count = Counter(
        n.id
        for tree in (*family.equations.values(), *family.initial.values())
        for n in ast.walk(tree)
        if isinstance(n, ast.Name)
    )
    found = {}
    for name, tree in family.equations.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
                continue
            for gain, signal in ((node.left, node.right), (node.right, node.left)):
                while isinstance(gain, ast.UnaryOp):
                    gain = gain.operand
                if (
                    isinstance(gain, ast.Name)
                    and gain.id in family.parameters
                    and count[gain.id] == 1
                    and _zero(signal, {driver})
                    and _names(signal) == {driver}
                ):
                    found[gain.id] = (name, node)
    return found


def _fresh_names(contract: dict, family: Family) -> tuple[str, str]:
    """Reserve the new state, its initialization alias and the new log rate."""
    used = set(family.parameters) | set(family.equations) | family.readings
    used.update(family.forcing)
    for field in ("external_inputs", "auxiliaries", "fixed_covariates"):
        used.update(contract.get(field, []))
    for i in range(len(used) + 1):
        name, rate = f"splitMemory{i}", f"splitLogRate{i}"
        if not used.intersection({name, f"state0_{name}", rate}):
            return name, rate
    raise AssertionError("Unreachable name exhaustion")


def _remove(tree: ast.expr, term: ast.BinOp) -> str:
    """Drop one certified product from the privately parsed memory RHS."""

    class Drop(ast.NodeTransformer):
        def visit_BinOp(self, node):
            if node is term:
                return ast.Constant(value=0)
            return self.generic_visit(node)

    return ast.unparse(_tidy(Drop().visit(tree)))


def _bindings(contract: dict, spec: dict) -> dict:
    """Carry only existing public bindings, never parent scores or free text."""
    evidence = spec.get("evidence", {})
    offsets = evidence.get("offsets", {})
    if any(
        k not in contract["targets"] or v not in contract["auxiliaries"]
        for k, v in offsets.items()
    ):
        raise ValueError("Unknown target or auxiliary in parent offsets")
    bindings = []
    for item in evidence.get("assignments", []):
        states = item["memory_states"]
        if not isinstance(states, list) or any(
            k not in spec["graph"]["initializers"] for k in states
        ):
            raise ValueError("Unknown parent memory binding")
        bindings.append(
            {"requirement_id": item["requirement_id"], "memory_states": list(states)}
        )
    return {"offsets": dict(offsets), "assignments": bindings}


def propose(
    contract: dict,
    spec: dict,
    *,
    target: str,
    memory: str,
    driver: str,
    parameters: dict,
    rate: float,
) -> dict | None:
    """Return a conditional affine edit, abstaining on unsupported structures.

    For z' = -l*z + F + b*u and y' = ... + a*z, replace z by a memory
    driven by F alone and add a*b*w to y', where w' = u - rate*w, w(0)=0.
    Keeping the original z(0) embeds the parent at rate=l. At other rates
    every zero-driver forecast is preserved for all exposed gain choices.
    The altered fit still needs the full public checks and numerical replay.
    """
    if isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a finite positive decay rate")
    if (
        target not in contract["targets"]
        or memory in contract["targets"]
        or driver not in contract["external_inputs"]
        or contract.get("balance")
        or contract.get("mode") in ("isolated", "transfer")
    ):
        return None
    block = recognize(spec, target)
    if not block or block["memory"] != memory or driver not in block["memory_forcing"]:
        return None
    family = Family(spec, contract["targets"])
    if set(parameters) != set(family.parameters):
        raise ValueError("Expected the complete fitted parent parameter vector")
    edges = spec["graph"]["sources"]
    # A separate client of this memory would lose its response to the driver.
    if any(memory in deps for n, deps in edges.items() if n not in {target, memory}):
        return None
    rhs = family.equations[memory]
    terms = _terms(family, driver)
    moved = [key for key, (name, _) in terms.items() if name == memory]
    if (
        len(moved) != 1
        or sum(isinstance(n, ast.Name) and n.id == driver for n in ast.walk(rhs)) != 1
    ):
        return None
    (gain,) = moved
    params = set(family.parameters)
    a = _affine(family.equations[target], params)[memory]
    b = _affine(rhs, params)[driver]
    state, log_rate = _fresh_names(contract, family)
    g = deepcopy(spec["graph"])
    f = validate_formula(g, spec["formula"] | {"parameters": parameters})
    g["variable_types"][state] = "differential"
    g["initializers"][state] = {"mode": "value", "scope": "shared_training"}
    g["sources"][state] = sorted([driver, state])
    g["sources"][memory] = sorted(set(edges[memory]) - {driver})
    g["sources"][target] = sorted([*edges[target], state])
    f["parameters"][log_rate] = math.log(rate)
    f["initializers"][state] = "0"
    f["equations"][state] = f"{driver}-exp({log_rate})*{state}"
    f["equations"][memory] = _remove(rhs, terms[gain][1])
    # Re-emit the validated tree so a comment in the proposed parent cannot
    # swallow the appended term. Keep the original memory coupling and sign.
    f["equations"][target] = (
        f"({ast.unparse(family.equations[target])})"
        f"+({ast.unparse(a)})*({ast.unparse(b)})*{state}"
    )
    try:
        formula = validate_formula(g, f)
    except ValueError:
        # A valid parent may already exhaust the operator or state budget.
        return None
    child = {
        "graph": g,
        "formula": formula,
        "evidence": _bindings(contract, spec),
    }
    if not discovery_checks.structure(contract, child, g["sources"])["valid"]:
        return None
    # For a fixed log rate, w is entirely known from the external schedule.
    # Joint affinity in every other generated variable and these gains is
    # preserved through each algebraic composition and each RK4 stage.
    revised = Family(child, contract["targets"])
    fixed = (set(revised.parameters) - terms.keys()) | set(revised.forcing) | {state}
    try:
        for tree in revised.equations.values():
            _affine(tree, fixed)
    except _NonAffine:
        return None
    return {
        "spec": child,
        "parameters": dict(child["formula"]["parameters"]),
        "state": state,
        "rate_parameter": log_rate,
        "memory_gain": gain,
        "gains": sorted(terms),
        "target_gains": sorted(
            key for key, (name, _) in terms.items() if name in (target, memory)
        ),
    }
