"""Recognize a closed affine cascade from restricted equations, before fitting."""

from __future__ import annotations

import ast

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.construction_parameter_audit import _affine, _NonAffine
from autoformalism.research.structural_span import Family


def _signs(node: ast.expr) -> set[int]:
    """Overestimate possible signs of a parameter-only expression on its domain.

    Parameter starts impose no sign restrictions. Even an absolute gain may
    vanish. An ambiguous denominator gives no information about the quotient.
    """
    unknown = {-1, 0, 1}
    if isinstance(node, ast.Constant):
        return {int(node.value > 0) - int(node.value < 0)}
    if isinstance(node, ast.UnaryOp):
        signs = _signs(node.operand)
        return {-s for s in signs} if isinstance(node.op, ast.USub) else signs
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("exp", "softplus", "sigmoid"):
            return {1}
        if node.func.id in ("abs", "sqrt"):
            return {0, 1}
        if node.func.id in ("min", "max"):
            select = min if node.func.id == "min" else max
            signs = _signs(node.args[0])
            for arg in node.args[1:]:
                signs = {select(a, b) for b in _signs(arg) for a in signs}
            return signs
    if isinstance(node, ast.BinOp):
        left, right = _signs(node.left), _signs(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if isinstance(node.op, ast.Sub):
                right = {-b for b in right}
            if any(a * b < 0 for a in left for b in right):
                return unknown
            return {a or b for a in left for b in right}
        if isinstance(node.op, ast.Mult) or (
            isinstance(node.op, ast.Div) and 0 not in right
        ):
            return {a * b for a in left for b in right}
        if isinstance(node.op, ast.Pow):
            exponent = RestrictedParser._signed_number(node.right)
            if exponent is not None and exponent > 0:
                return {s ** int(exponent) for s in left}
    return unknown


def _initial_reads(family: Family, states: set[str]) -> list[str]:
    """Trace the two initials through the validated shared initialization DAG."""
    reads = set()
    needed = set(states)
    for state in reversed(family.initial_order):
        if state in needed:
            rule = family.rules[state]
            if rule["mode"] == "observed_initial":
                reads.add(rule["channel"])
            else:
                reads.update(rule.get("public_initials", ()))
                needed.update(rule.get("state_initials", ()))
    return sorted(reads)


def recognize(spec: dict, target: str) -> dict | None:
    """Return dependencies of a two-state affine decay subsystem if proved.

    For external signals u, require the form
        y' = -k y + a z + b.u + c,    z' = -l z + d.u + e.
    All coefficients are shared constants with k,l strictly positive. Either
    state can have downstream dependents. Extra state inputs, algebraic
    intermediates, explicit time dependence or uncertain signs abstain.

    Invalid formula or initialization declarations fail validation. The caller
    checks the actual readings, schedules, interpolation and sampling grid.
    """
    graph = spec["graph"]
    kinds = graph["variable_types"]
    if kinds.get(target) != "differential":
        return None
    family = Family(spec, [target])
    sources = graph["sources"]
    upstream = (set(sources[target]) & kinds.keys()) - {target}
    if len(upstream) != 1:
        return None
    (memory,) = upstream
    memory_inputs = set(sources[memory]) & kinds.keys()
    if kinds[memory] != "differential" or memory_inputs - {memory}:
        return None
    target_forcing = set(sources[target]) - kinds.keys()
    memory_forcing = set(sources[memory]) - kinds.keys()
    forcing = target_forcing | memory_forcing
    if "t" in forcing:
        return None
    for state in (target, memory):
        try:
            form = _affine(family.equations[state], set(family.parameters))
        except _NonAffine:
            return None
        if state not in form or _signs(form[state]) != {-1}:
            return None
    return {
        "target": target,
        "memory": memory,
        "forcing": sorted(forcing),
        "target_forcing": sorted(target_forcing),
        "memory_forcing": sorted(memory_forcing),
        "initial_reads": _initial_reads(family, {target, memory}),
    }
