"""Remove one independent input term when a declared delayed loss remains."""

from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy

from autoformalism.research import decay_revision, discovery_checks
from autoformalism.research.construction_parameter_audit import _affine, _NonAffine
from autoformalism.research.decay_structure import _signs
from autoformalism.research.freeze_contract import _witness
from autoformalism.research.structural_span import Family
from autoformalism.research.trajectory_function_fitting import validate_formula


def _scaled(node: ast.expr) -> tuple[ast.expr, float]:
    """Unwrap an optional division by a strictly positive literal."""
    match node:
        case ast.BinOp(left=x, op=ast.Div(), right=ast.Constant(value=d)) if d > 0:
            return x, float(d)
    return node, 1.0


def _relaxation(rhs: ast.expr, target: str, memory: str) -> dict | None:
    """Recognize exp(q)/D * (target/E - memory) up to product order."""
    if not isinstance(rhs, ast.BinOp) or not isinstance(rhs.op, ast.Mult):
        return None
    for factor, change in ((rhs.left, rhs.right), (rhs.right, rhs.left)):
        rate, d = _scaled(factor)
        match rate, change:
            case (
                ast.Call(func=ast.Name(id="exp"), args=[ast.Name(id=q)]),
                ast.BinOp(left=x, op=ast.Sub(), right=ast.Name(id=m)),
            ) if m == memory:
                source, e = _scaled(x)
                if isinstance(source, ast.Name) and source.id == target:
                    return {"rate_parameter": q, "rate_scale": d, "input_scale": e}
    return None


def _magnitude(node: ast.expr, sign: int) -> str | None:
    """Require a magnitude multiplied only by factors of definite sign."""
    match node:
        case ast.Call(func=ast.Name(id="abs"), args=[ast.Name(id=p)]) if sign == 1:
            return p
        case ast.UnaryOp(op=ast.USub(), operand=x):
            return _magnitude(x, -sign)
        case ast.BinOp(left=x, op=ast.Mult() | ast.Div(), right=y):
            if (right := _signs(y)) in ({1}, {-1}):
                return _magnitude(x, sign * right.pop())
            if isinstance(node.op, ast.Mult) and (left := _signs(x)) in ({1}, {-1}):
                return _magnitude(y, sign * left.pop())
    return None


def _local_parameters(f: Family, target: str, m: str, loss: dict) -> dict | None:
    """Bind a delayed positive contribution and a negative conversion to stock."""
    readout, stock, base = loss["name"], loss["stock"], loss["baseline"]
    lag = _relaxation(f.equations[m], target, m)
    if not lag:
        return None
    params = set(f.parameters)
    try:
        out = _affine(f.equations[readout], params)
        rhs = _affine(f.equations[stock], params)
    except _NonAffine:
        return None
    if (
        set(out) != {base, m}
        or not isinstance(out[base], ast.Constant)
        or out[base].value != 1
        or stock not in rhs
        or _signs(rhs[stock]) != {-1}
        or readout not in rhs
    ):
        return None
    gain, sink = _magnitude(out[m], 1), _magnitude(rhs[readout], -1)
    counts = Counter(
        n.id
        for expr in (*f.equations.values(), *f.initial.values())
        for n in ast.walk(expr)
        if isinstance(n, ast.Name)
    )
    roles = {lag["rate_parameter"], gain, sink}
    if len(roles) != 3 or not roles <= params or any(counts[k] != 1 for k in roles):
        return None
    return lag | {"readout_gain": gain, "loss_gain": sink}


def _isolated(
    edges: dict, driver: str, target: str, m: str, u: str, stock: str
) -> bool:
    """Require the edited graph to lose the response if the loss link is cut."""
    for node, clients in ((m, {u}), (u, {stock}), (stock, set())):
        if {n for n, deps in edges.items() if node in deps and n != node} != clients:
            return False
    cut = edges | {u: []}
    return (
        bool(_witness(edges, driver, target, set()))
        and not _witness(cut, driver, stock, set())
        and not _witness(cut, target, stock, set())
    )


def propose(
    contract: dict, spec: dict, *, driver: str, target: str, parameters: dict
) -> dict | None:
    """Delete a private external gain while preserving the required delayed path.

    The original equations at zero direct gain are embedded exactly. Role
    names come from the public removal contract and its checked bindings.
    A downstream replay must still verify the effective response and signs.
    """
    loss = contract.get("removal")
    if (
        not loss
        or contract.get("balance")
        or contract.get("mode") != "system"
        or loss["driver"] != target
        or target not in contract["targets"]
        or driver not in contract["external_inputs"]
        or loss["baseline"] not in contract["auxiliaries"]
    ):
        return None
    stock, u = loss["stock"], loss["name"]
    if not any(
        rule["kind"] == "delayed_path"
        and rule["requirement_id"] == loss["id"]
        and rule["source"] == target
        and rule["target"] == stock
        for rule in contract["required_paths"]
    ):
        return None
    f = Family(spec, contract["targets"])
    if set(parameters) != set(f.parameters):
        raise ValueError("Expected the complete fitted parent parameter vector")
    evidence = decay_revision._bindings(contract, spec)
    bound = [
        r["memory_states"]
        for r in evidence["assignments"]
        if r["requirement_id"] == loss["id"]
    ]
    if len(bound) != 1 or len(bound[0]) != 1:
        return None
    (m,) = bound[0]
    graph = deepcopy(spec["graph"])
    edges = graph["sources"]
    if (
        stock not in contract["targets"]
        or m in contract["targets"]
        or any(
            f.rules.get(n, {}).get("mode") != "observed_initial"
            or f.rules[n]["channel"] != n
            for n in (stock, target)
        )
        or u not in f.algebraic
        or driver in f.readings
        or len({stock, target, m, u}) != 4
        or sum(
            isinstance(n, ast.Name) and n.id == driver
            for n in ast.walk(f.equations[stock])
        )
        != 1
    ):
        return None
    local = _local_parameters(f, target, m, loss)
    terms = [
        (p, term)
        for p, (n, term) in decay_revision._terms(f, driver).items()
        if n == stock
    ]
    if local is None or len(terms) != 1:
        return None
    ((direct, product),) = terms
    edges[stock] = sorted(set(edges[stock]) - {driver})
    if not _isolated(edges, driver, target, m, u, stock):
        return None
    formula = validate_formula(
        spec["graph"], spec["formula"] | {"parameters": parameters}
    )
    del formula["parameters"][direct]
    formula["equations"][stock] = decay_revision._remove(f.equations[stock], product)
    try:
        formula = validate_formula(graph, formula)
    except ValueError:
        # A second use of the driver or a newly inactive source prevents removal.
        return None
    child = {"graph": graph, "formula": formula, "evidence": evidence}
    if not discovery_checks.structure(contract, child, edges)["valid"]:
        return None
    return {
        "spec": child,
        "parameters": dict(formula["parameters"]),
        "driver": driver,
        "target": target,
        "downstream": stock,
        "memory": m,
        "readout": u,
        "direct_gain": direct,
        **local,
    }
