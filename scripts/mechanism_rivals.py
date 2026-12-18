"""Generate diagnostic rival equations for typed graph claims in locked models.

No benchmark identifiers, outcome residuals, prompt keywords or test labels.
Only claims about a path in the ongoing equations are evaluated here.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from itertools import product
from math import prod

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.input_removal_control import _clamp, remove_driver
from autoformalism.staged_topology import content_hash


def claims(contract: dict) -> list[dict]:
    """Compile a unique list. The same assertion never creates a second switch."""
    items = [("input", name, "") for name in contract["required_inputs"]] + [
        (p["kind"], p["source"], p["target"]) for p in contract["required_paths"]
    ]
    if any(k not in {"path", "delayed_path", "input"} or s == t for k, s, t in items):
        raise ValueError("Unsupported graph requirement")
    return [
        dict(zip(("kind", "source", "target"), row, strict=True))
        for row in sorted(set(items))
    ]


def frontier(claim: dict, sources: dict, states: set, targets: list) -> list[str]:
    """Collect last edges of simple paths. A delay needs an internal state."""
    driver = claim["source"]
    delayed = claim["kind"] == "delayed_path"
    endpoints = [claim["target"]] if claim["target"] else targets
    remaining = 10000

    def visit(node, seen, memory):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError("Simple path search exceeded budget")
        if node in seen:
            return False
        if node == driver:
            return memory or not delayed
        return any(
            visit(x, seen | {node}, memory or node in states)
            for x in sources.get(node, ())
        )

    return sorted(
        {last for y in endpoints for last in sources[y] if visit(last, {y}, False)}
    )


def _instantaneous(spec: dict, mediator: str, driver: str) -> str | None:
    """Reuse a one-driver initial map as an explicit instantaneous rival."""
    rule = spec["graph"]["initializers"].get(mediator, {})
    if (
        rule.get("mode") != "map"
        or rule.get("public_initials") != [driver]
        or rule.get("state_initials")
    ):
        return None
    text = spec["formula"]["initializers"][mediator]
    parser = RestrictedParser()
    if driver not in parser.parse(text, location="initial").symbols:
        return None
    return text


def _replace(text: str, symbol: str, expression: str) -> str:
    """Substitute one exact variable in the approved expression grammar."""
    parser = RestrictedParser()
    replacement = parser.parse(expression, location="replacement").tree.body

    class Replace(ast.NodeTransformer):
        def visit_Name(self, node):
            return replacement if node.id == symbol else node

    tree = Replace().visit(parser.parse(text, location="original").tree)
    return ast.unparse(tree)


def _edit(spec: dict, target: str, replacements: dict) -> None:
    """Rebind a terminal equation. Other uses of a shared state are unchanged."""
    graph, formula = spec["graph"], spec["formula"]
    eq = formula["equations"]
    text = eq[target]
    for symbol, value in replacements.items():
        text = (
            _replace(text, symbol, value)
            if isinstance(value, str)
            else _clamp(text, symbol, value)[0]
        )
    eq[target] = text
    parser = RestrictedParser()
    params = formula["parameters"]
    graph["sources"][target] = sorted(
        parser.parse(text, location=target).symbols - params.keys()
    )
    used = set()
    for field in ("equations", "initializers"):
        for k, expression in formula[field].items():
            used.update(parser.parse(expression, location=k).symbols)
    formula["parameters"] = {k: v for k, v in params.items() if k in used}
    spec["formula"] = solver.validate_formula(graph, formula)


def _edits(spec: dict, claim: dict, last: list[str], centers: dict) -> list:
    """Choose whole-driver removal, terminal cuts or an instantaneous substitution."""
    options = [None]
    if not last:
        return options
    driver = claim["source"]
    # Where a supplied signal fans out through several incoming edges, cut
    # at the source. Cutting every terminal edge also deletes unrelated paths.
    if claim["kind"] == "input" or (
        len(last) > 1 and driver not in spec["graph"]["variable_types"]
    ):
        return [None, ("remove", driver, centers[driver])]
    target = claim["target"]
    options.append(("cut", target, {s: centers[s] for s in last}))
    if claim["kind"] == "delayed_path" and len(last) == 1:
        value = _instantaneous(spec, last[0], driver)
        if value is not None:
            options.append(("current", target, {last[0]: value}))
    return options


def generate(model: dict, centers: dict, limit: int = 256) -> tuple[list, list]:
    """Exhaust a bounded product, relabel actual routes and collapse duplicate edits."""
    contract, original = model["contract"], model["spec"]
    typed = claims(contract)
    if not typed:
        raise ValueError("No supported claims")
    targets = contract["targets"]
    states = set(original["graph"]["initializers"])
    p = model["fit"]["parameters"]
    parent = {k: deepcopy(original[k]) for k in ("formula", "graph")}
    parent["formula"]["parameters"] = dict(p)
    parent["formula"] = solver.validate_formula(parent["graph"], parent["formula"])
    src = solver._effective_sources(parent["graph"], parent["formula"], p)
    choices = [
        _edits(parent, c, frontier(c, src, states, targets), centers) for c in typed
    ]
    if prod(map(len, choices)) > limit:
        raise ValueError("Rival enumeration exceeded budget")
    variants = {}
    for actions in product(*choices):
        child = deepcopy(parent)
        edits = [a for a in actions if a]
        touched = set()
        # Apply whole-driver removals last, including in any new expressions.
        for kind, key, values in edits:
            if kind == "remove":
                continue
            edges = {(key, s) for s in values}
            if edges & touched:
                raise ValueError("Overlapping terminal edits need a joint rule")
            _edit(child, key, values)
            touched.update(edges)
        for kind, key, level in edits:
            if kind == "remove" and any(
                key in deps for deps in child["graph"]["sources"].values()
            ):
                child = remove_driver(child, child["formula"], key, level)
        f = child["formula"]
        # Compare syntax trees so differences in whitespace do not create mass.
        identity = content_hash(
            {
                field: {
                    k: ast.dump(RestrictedParser().parse(v, location=k).tree)
                    for k, v in f[field].items()
                }
                for field in ("equations", "initializers")
            }
            | {"parameters": f["parameters"], "rules": child["graph"]["initializers"]}
        )
        if identity in variants:
            continue
        active = solver._effective_sources(child["graph"], f, f["parameters"])
        truth = [bool(frontier(c, active, states, targets)) for c in typed]
        variants[identity] = {
            "id": identity,
            "truth": truth,
            "spec": child,
            "edits": [list(action) for action in edits],
        }
    return typed, list(variants.values())
