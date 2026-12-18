"""Nominate nested coefficient sets for training-only compensation checks.

Selection uses the fitted graph and structured feedback. It neither interprets
prose nor changes a parameter, a fit constraint or a previous model decision.
"""

from __future__ import annotations

import ast
from collections import Counter
from math import isfinite

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.structural_span import Family
from autoformalism.staged_topology import content_hash


class _Unsupported(ValueError):
    """A valid diagnostic cannot be formed under this selection policy."""


def _names(tree: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _term(tree: ast.AST, source: str, keys: set[str], signals: set[str]) -> set[str]:
    """Isolate one source summand even inside a shifted or scaled readout.

    Keep scales specific to the source, but never a gain that also scales a
    sibling response. Withhold the small arm for repeated or mixed drivers.
    """
    if sum(isinstance(n, ast.Name) and n.id == source for n in ast.walk(tree)) != 1:
        return set()
    factors, excluded = set(), set()
    while isinstance(tree, (ast.UnaryOp, ast.BinOp)):
        if isinstance(tree, ast.UnaryOp):
            tree = tree.operand
            continue
        left = source in _names(tree.left)
        sibling = _names(tree.right if left else tree.left)
        if isinstance(tree.op, (ast.Add, ast.Sub)):
            # A numerical centering constant is part of the scaled signal.
            if sibling:
                excluded.update(factors | sibling)
        elif isinstance(tree.op, ast.Mult) or (isinstance(tree.op, ast.Div) and left):
            if sibling & signals:
                return set()
            factors.update(sibling)
        else:
            break
        tree = tree.left if left else tree.right
    symbols = _names(tree)
    if symbols & signals != {source}:
        return set()
    return (keys & (factors | symbols)) - excluded


def _verified(spec: dict, fit: dict, free: list[str]) -> Family:
    """Bind the active edges to a fitted vector and an explicit optimizer mask."""
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    params = fit["parameters"]
    if (
        fit["status"] != "fitted"
        or fit["graph_sha256"] != content_hash(graph)
        or fit["formula_sha256"] != content_hash(formula)
        or params.keys() != formula["parameters"].keys()
        or not all(type(v) in (int, float) and isfinite(v) for v in params.values())
        or not isinstance(free, list)
        or len(set(free)) != len(free)
        or set(free) - params.keys()
        or fit["effective_sources"] != solver._effective_sources(graph, formula, params)
    ):
        raise _Unsupported("Unverified fit, active edges or free coordinates")
    return Family(spec, sorted(fit["scales"]))


def _route(advice: dict, fit: dict) -> tuple[str, list[str]]:
    """Require a positive nomination on a live edge between measured outputs."""
    if (
        advice.get("training_only") is not True
        or advice.get("diagnostic_only") is not True
        or advice.get("causal_attribution") is not False
        or advice.get("change_locked_decision") is not False
        or advice.get("action")
        not in {"continue_fitting", "verify_refit", "review_interaction"}
    ):
        raise _Unsupported("No training diagnostic")
    source = advice["focus"]["target"]
    receivers = set()
    for edge in advice["paths"]["substitutions"]:
        if edge["joint_review"] is False:
            continue
        target = edge["target"]
        if (
            edge["joint_review"] is not True
            or edge.get("change_rmse") != "higher_error"
            or source != edge["source"]
            or target == source
            or target in receivers
            or {source, target} - fit["scales"].keys()
            or source not in fit["effective_sources"][target]
        ):
            raise _Unsupported("Inconsistent or inactive joint review")
        receivers.add(target)
    if not receivers:
        raise _Unsupported("No joint review")
    return source, sorted(receivers)


def select(spec: dict, fit: dict, free: list[str], advice: dict) -> dict:
    """Restrict the refit arms to coefficients owned by exactly one equation.

    Multiple nominated receivers share one joint arm. The narrower term arm
    requires one receiver with a uniquely isolated source-dependent term.
    """
    base = {
        "status": "withheld",
        "training_only": True,
        "source": None,
        "receivers": [],
        "blocks": {},
        "metadata": {},
    }
    try:
        family = _verified(spec, fit, free)
        source, receivers = _route(advice, fit)
    except _Unsupported as err:
        return base | {"reason": str(err)}
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
    ):
        return base | {"reason": "Missing or inconsistent fit, graph or joint review"}

    symbols = {name: _names(tree) for name, tree in family.equations.items()}
    owners = Counter(k for keys in symbols.values() for k in keys)
    initial = set().union(*map(_names, family.initial.values()))
    available = {k for k in free if owners[k] == 1 and k not in initial}
    by_equation = {n: sorted(symbols[n] & available) for n in [source, *receivers]}
    metadata = {
        "by_equation": by_equation,
        "shared_or_initial": sorted(set(free) - available),
        "fixed": sorted(set(family.parameters) - set(free)),
        "isolated": [],
    }
    base.update(source=source, receivers=receivers, metadata=metadata)
    if not all(by_equation.values()):
        return base | {"reason": "No exclusive free parameter in a nominated equation"}
    upstream = by_equation[source]
    downstream = sorted(k for n in receivers for k in by_equation[n])
    blocks = {
        "source": upstream,
        "receiver": downstream,
        "coupled": sorted(upstream + downstream),
    }
    if len(receivers) == 1:
        n = receivers[0]
        term = _term(
            family.equations[n],
            source,
            set(downstream),
            set(spec["graph"]["sources"][n]),
        )
        if term:
            metadata["isolated"] = sorted(term)
            blocks["term"] = sorted(set(upstream) | term)
    return base | {
        "status": "selected",
        "reason": "Active joint review with exclusive free coordinates",
        "blocks": blocks,
    }
