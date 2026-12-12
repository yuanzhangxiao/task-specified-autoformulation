"""Separate equation reachability from input coverage on a fitting subset."""

from __future__ import annotations

import ast
from collections import Counter

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.freeze_contract import _witness
from autoformalism.research.trajectory_function_fitting import _rows, validate_formula


def _coverage(signals: dict[str, tuple[float, ...]]) -> dict:
    """Count events, never samples. A constant offset need not be zero."""
    flat = {k: y[0] for k, y in signals.items() if min(y) == max(y)}
    nonzero = sorted(k for k, y in signals.items() if any(y))
    level = None
    if flat:
        value, count = Counter(flat.values()).most_common(1)[0]
        if count > len(signals) / 2:
            level = value
    departures = sorted(k for k in signals if level is None or flat.get(k) != level)
    if not nonzero:
        status = "unexcited"
    elif not departures:
        status = "constant"
    elif len(nonzero) == 1 or len(departures) == 1:
        status = "single_event"
    else:
        status = "multiple_events"
    return {
        "status": status,
        "support_ids": nonzero,
        "varying_ids": sorted(signals.keys() - flat.keys()),
        "constant_baseline": level,
        "rare_ids": (nonzero if len(nonzero) == 1 else departures)
        if status == "single_event"
        else [],
    }


def _zero(node: ast.AST, absent: set[str]) -> bool:
    """Prove a zero input, optionally centered at zero and divided by a literal."""
    if isinstance(node, ast.Name):
        return node.id in absent
    if isinstance(node, ast.Constant):
        return node.value == 0
    if isinstance(node, ast.UnaryOp):
        return _zero(node.operand, absent)
    if isinstance(node, ast.BinOp) and _zero(node.left, absent):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return _zero(node.right, absent)
        return (
            isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and node.right.value != 0
        )
    return False


def _gain(node: ast.AST) -> bool:
    """Recognize only direct, absolute and squared gains with no domain guard."""
    if isinstance(node, ast.Call) and node.func.id == "abs":
        node = node.args[0]
    elif (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and isinstance(node.right, ast.Constant)
        and node.right.value == 2
    ):
        node = node.left
    return isinstance(node, ast.Name)


def _inactive(formula: dict, absent: set[str]) -> dict:
    """Fix a gain only when every occurrence multiplies a certified zero."""
    if not absent:
        return {}
    parser = RestrictedParser()
    candidates = dict(formula["parameters"])

    def retain_live(node: ast.AST) -> None:
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mult)
            and (
                (_gain(node.left) and _zero(node.right, absent))
                or (_gain(node.right) and _zero(node.left, absent))
            )
        ):
            return
        if isinstance(node, ast.Name):
            candidates.pop(node.id, None)
        for child in ast.iter_child_nodes(node):
            retain_live(child)

    for field in ("equations", "initializers"):
        for name, expression in formula[field].items():
            retain_live(parser.parse(expression, location=name).tree)
    return candidates


def analyze_support(contract: dict, spec: dict, rows: list[dict]) -> dict:
    """Audit forced RHS paths and training support, without claiming identification.

    Reachability is structural. A supplied auxiliary correlated with an input
    cannot establish an explicit path. Initial readings cannot transmit a later
    forcing change. A single event still cannot establish transfer to new doses.
    """
    train = _rows(rows, "train")
    graph = spec["graph"]
    formula = validate_formula(graph, spec["formula"])
    edges = graph["sources"]
    targets = set(contract["targets"])
    external = set(contract["external_inputs"])
    required = set(contract.get("required_inputs", []))
    if (
        external != train[0].inputs.keys()
        or targets != train[0].targets.keys()
        or not required <= external
        or not targets <= edges.keys()
        or external & (edges.keys() | formula["parameters"].keys())
    ):
        raise ValueError("Inconsistent public input or target roles")

    inputs = {}
    rare = set()
    absent = set()
    for name in sorted(external):
        row = _coverage({r.trajectory_id: r.inputs[name] for r in train})
        reachable = sorted(t for t in targets if _witness(edges, name, t, set()))
        if reachable:
            rare.update(row["rare_ids"])
        if row["status"] == "unexcited":
            absent.add(name)
        inputs[name] = row | {"reachable_targets": reachable}
    unused = {n for n in inputs if not inputs[n]["reachable_targets"]}
    missing = []
    states = set(graph["initializers"])
    for path in contract.get("required_paths", []):
        source, target = path["source"], path["target"]
        if not _witness(edges, source, target, set()):
            missing.append(path | {"status": "missing_required_path"})
        elif (
            path["kind"] == "delayed_path"
            and target not in states
            and (not states or not _witness(edges, source, target, states))
        ):
            missing.append(path | {"status": "missing_dynamic_path"})
    return {
        "inputs": inputs,
        "fixed": _inactive(formula, absent),
        "rare_events": sorted(rare),
        "unused_inputs": sorted(unused),
        "missing_inputs": sorted(unused & required),
        "missing": missing,
    }
