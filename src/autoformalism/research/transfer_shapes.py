"""Propose bounded changes to a single delayed connection in a fitted graph."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, log

from autoformalism.research import decay_revision, discovery_checks, transfer_design
from autoformalism.research.construction_parameter_audit import (
    _ExpansionLimit,
    _NonAffine,
)
from autoformalism.research.freeze_contract import _witness
from autoformalism.research.indirect_route import _scaled
from autoformalism.research.structural_span import Family
from autoformalism.research.trajectory_function_fitting import validate_formula


def _names(contract: dict, f: Family) -> Iterator[tuple[str, str, str]]:
    """Reserve identifiers, including unused public names and initial aliases."""
    used = set(f.parameters) | set(f.equations) | f.readings | set(f.forcing)
    for field in ("external_inputs", "auxiliaries", "fixed_covariates"):
        used.update(contract.get(field, []))
    for i in range(len(used) + 2):
        state = f"transferMemory{i}"
        rate, shape = f"transferLogRate{i}", f"transferLogShape{i}"
        if not used.intersection({state, f"state0_{state}", rate, shape}):
            yield state, rate, shape


def _response(x: str, family: str, shape: str | None) -> str:
    """Odd, bounded, monotone nonlinear alternatives on normalized coordinates.

    S(a,z) = z sqrt((1+a)/(1+a z²)) has positive derivative for all real z.
    Both shapes fix zero and one and approach the identity as q tends to zero.
    At one, saturation has slope 1/(1+q), cooperation (1+3q)/(1+2q).
    """
    if not shape:
        return x
    q = f"exp({shape})"
    a, z = q, f"({x})"
    if family == "parallel_cooperative":
        a = f"({q}/(1+{q}))"
        z = f"({z}*(1+{q}*{z}**2)/(1+{q}))"
    return f"{z}*sqrt((1+{a})/(1+{a}*{z}**2))"


def _replace(tree: ast.expr, memory: str, state: str, parallel: bool) -> str:
    """Edit the checked operand only. Keep the parent coefficient outside it."""

    class Replace(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id != memory:
                return node
            new = ast.Name(id=state, ctx=ast.Load())
            if not parallel:
                return new
            return ast.BinOp(
                ast.BinOp(node, ast.Add(), new), ast.Div(), ast.Constant(2)
            )

    return ast.unparse(Replace().visit(deepcopy(tree)))


@dataclass(frozen=True)
class _Route:
    parsed: Family
    lag: dict
    graph: dict
    formula: dict
    bindings: dict


def _recognize(
    contract: dict,
    spec: dict,
    upstream: str,
    memory: str,
    input_scale: float,
    parameters: dict,
) -> _Route | None:
    """Require an isolated affine client, private gains and a causal initial value."""
    if isinstance(input_scale, bool) or not isfinite(input_scale) or input_scale <= 0:
        raise ValueError("Expected a finite positive input scale")
    if contract.get("mode") != "system" or contract.get("balance"):
        return None
    f = Family(spec, contract["targets"])
    if set(parameters) != set(f.parameters):
        raise ValueError("Expected the complete fitted parent parameter vector")
    graph = spec["graph"]
    formula = validate_formula(graph, spec["formula"] | {"parameters": parameters})
    edges = graph["sources"]
    if (
        memory in f.targets
        or memory not in f.initial
        or upstream == memory
        or _witness(edges, memory, upstream, set())
        or any(r.get("state_initials") for r in f.rules.values())
    ):
        return None
    try:
        lag = transfer_design._local(f, edges, memory, upstream, set(f.parameters))
    except (_NonAffine, _ExpansionLimit):
        return None
    if not lag or lag["input_scale"] != input_scale:
        return None
    x0 = f.initial[memory]
    initial, scale = _scaled(x0)
    if not (
        (isinstance(x0, ast.Constant) and x0.value == 0)
        or (
            isinstance(initial, ast.Name)
            and initial.id == upstream
            and scale == input_scale
        )
    ):
        return None
    bindings = decay_revision._bindings(contract, spec)
    if not discovery_checks.structure(contract, spec, edges)["valid"]:
        return None
    return _Route(f, lag, graph, formula, bindings)


def _build(contract: dict, route: _Route, family: str) -> dict | None:
    """Rewrite one occurrence only and verify the new binding on the actual graph."""
    lag = route.lag
    memory = lag["memory"]
    client = lag["readout"] or lag["downstream"]
    original = lag["rate_parameter"]
    names = _names(contract, route.parsed)
    first, rate, log_shape = next(names)
    parallel = family.startswith("parallel_")
    shape = (
        log_shape if family in {"parallel_saturating", "parallel_cooperative"} else None
    )
    parent = route.formula["parameters"]
    if family == "erlang_three":
        states = [first, next(names)[0]]
        rate = original
        starts = [parent | {rate: parent[rate] + log(k)} for k in (1.5, 3)]
    else:
        states = [first]
        starts = [
            parent
            | {rate: parent[original] + sign * log(2)}
            | ({shape: -sign * log(4)} if shape else {})
            for sign in (1, -1)
        ]
    graph, child, evidence = deepcopy((route.graph, route.formula, route.bindings))
    previous = memory
    for state in states:
        graph["variable_types"][state] = "differential"
        graph["initializers"][state] = deepcopy(route.parsed.rules[memory])
        graph["sources"][state] = sorted([state, previous])
        x0 = ast.unparse(route.parsed.initial[memory])
        child["initializers"][state] = _response(x0, family, shape)
        driver = _response(previous, family, shape)
        child["equations"][state] = (
            f"exp({rate})/{lag['rate_scale']}*({driver}-{state})"
        )
        previous = state
    sources = set(graph["sources"][client]) | {previous}
    if not parallel:
        sources.remove(memory)
    graph["sources"][client] = sorted(sources)
    child["equations"][client] = _replace(
        route.parsed.equations[client], memory, previous, parallel
    )
    for binding in evidence["assignments"]:
        if memory in binding["memory_states"]:
            binding["memory_states"].extend(states)
    child["parameters"] = starts[0] | parent
    try:
        child = validate_formula(graph, child)
    except ValueError:
        # The edit may exceed the grammar's state, parameter or expression cap.
        return None
    proposal = {"graph": graph, "formula": child, "evidence": evidence}
    if not discovery_checks.structure(contract, proposal, graph["sources"])["valid"]:
        return None
    return {
        "family": family,
        "spec": proposal,
        "parameters": dict(child["parameters"]),
        "starts": starts,
        "new_parameters": sorted(child["parameters"].keys() - parent.keys()),
        "cascade_memory": previous,
        "cascade_memories": states,
        "cascade_rate_parameter": rate if rate != original else None,
        "shape_parameter": shape,
    }


def propose(
    contract: dict,
    spec: dict,
    *,
    upstream: str,
    memory: str,
    input_scale: float,
    parameters: dict,
) -> list[dict]:
    """Change timing or shape without adding another external-input pathway.

    For x' = k(u/E - x), introduce w' = r(phi(x) - w), w(0) = phi(x(0)).
    Cascade reads w alone. Parallel variants read (x+w)/2, retaining a constant
    shortest-path gain through x. The parallel linear control isolates timing.
    Fitting and effective signed pathway checks are separate from proposal.
    """
    route = _recognize(contract, spec, upstream, memory, input_scale, parameters)
    if route is None:
        return []
    menu = ("cascade", "parallel_linear", "parallel_saturating", "parallel_cooperative")
    return [entry for name in menu if (entry := _build(contract, route, name))]


def propose_three(
    contract: dict,
    spec: dict,
    *,
    upstream: str,
    memory: str,
    input_scale: float,
    parameters: dict,
) -> dict | None:
    """Add two more stages with the same positive rate and causal initial value."""
    route = _recognize(contract, spec, upstream, memory, input_scale, parameters)
    return _build(contract, route, "erlang_three") if route else None
