"""Controlled omission of one supplied signal in a fitted analytic model."""

from __future__ import annotations

import ast
from copy import deepcopy
from math import isfinite

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.trajectory_function_fitting import validate_formula
from autoformalism.search.requirement_feedback import _simplify


def _clamp(text: str, driver: str, baseline: float) -> tuple[str, frozenset[str]]:
    """Substitute an exact symbol, preserving precedence even for negative bases."""
    parser = RestrictedParser()
    value = parser.parse(text, location="control")
    if driver not in value.symbols:
        return text, value.symbols

    class Clamp(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return ast.Constant(baseline) if node.id == driver else node

        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            if isinstance(node.op, ast.Div) and any(
                isinstance(n, ast.Name) and n.id == driver for n in ast.walk(node.right)
            ):
                raise ValueError("Unsupported intervention in a denominator")
            return self.generic_visit(node)

    class SignedLiterals(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.expr:
            if node.value < 0:
                return ast.UnaryOp(ast.USub(), ast.Constant(-node.value))
            return node

    tree = _simplify(Clamp().visit(value.tree))
    changed = ast.unparse(SignedLiterals().visit(tree))
    try:
        symbols = parser.parse(changed, location="control").symbols
    except ModelValidationError as error:
        raise ValueError(str(error)) from error
    return changed, symbols


def remove_driver(spec: dict, fit: dict, driver: str, baseline: float) -> dict:
    """Clamp an external forcing in equations and initialization without refitting.

    The caller supplies an input from the training inventory and a reference level.
    Screening evidence describes the original proposal. Recompute all effective
    paths and feasibility checks from the returned equations before using them.
    """
    if (
        isinstance(baseline, bool)
        or not isinstance(baseline, int | float)
        or not isfinite(baseline)
        or abs(baseline) > 1e12
    ):
        raise ValueError("Invalid control baseline")
    child = deepcopy(spec)
    graph = child["graph"]
    parameters = fit["parameters"]
    if parameters.keys() != child["formula"]["parameters"].keys():
        raise ValueError("Fitted parameter inventory differs")
    formula = validate_formula(graph, child["formula"] | {"parameters": parameters})
    if (
        driver == "t"
        or driver in graph["variable_types"]
        or not any(driver in deps for deps in graph["sources"].values())
    ):
        raise ValueError("Expected a supplied driver used on the right-hand side")
    for name, rule in graph["initializers"].items():
        if rule.get("channel") == driver:
            graph["initializers"][name] = {
                "mode": "map",
                "public_initials": [],
                "state_initials": [],
            }
            formula["initializers"][name] = repr(float(baseline))
    used = set()
    for field in ("equations", "initializers"):
        for name, original in formula[field].items():
            text, symbols = _clamp(original, driver, float(baseline))
            used.update(symbols & parameters.keys())
            formula[field][name] = text
            if field == "equations":
                graph["sources"][name] = sorted(symbols - parameters.keys())
                continue
            rule = graph["initializers"][name]
            for key, prefix in (("public_initials", ""), ("state_initials", "state0_")):
                if key in rule:
                    rule[key] = [n for n in rule[key] if prefix + n in symbols]
    formula["parameters"] = {p: v for p, v in parameters.items() if p in used}
    child["formula"] = validate_formula(graph, formula)
    return child
