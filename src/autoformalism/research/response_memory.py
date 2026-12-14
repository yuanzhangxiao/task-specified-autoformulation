"""Nested T2 control with a signed, normalized, causal insulin-drive memory."""

from __future__ import annotations

import ast
import math
from copy import deepcopy

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import discovery_checks as checks
from autoformalism.research.feature_refit import FeatureSearch
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.trajectory_function_fitting import (
    _effective_sources,
    validate_formula,
)
from autoformalism.staged_topology import content_hash

STATE = "responseZ"
GAIN = "responseGain"
RATE = "responseLogRate"
SOURCES = ("Gp", "Gt", "autoM0")
MIN_MINUTES, MAX_MINUTES = 2.0, 180.0


def extend(parameters: dict, minutes: float) -> dict:
    """Embed a parent point exactly at zero new gain, with a free log rate."""
    if {GAIN, RATE, STATE}.intersection(parameters):
        raise ValueError("Response memory parameter collision")
    if not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise ValueError("Response time outside the search interval")
    return parameters | {GAIN: 0.0, RATE: -math.log(minutes)}


def bound(model: FeatureSearch) -> None:
    """Intersect optimizer bounds with the physical log-rate interval in place."""
    index = model.names.index(RATE)
    start = model.origin[model.e.keys.index(RATE)]
    low, high = -math.log(MAX_MINUTES), -math.log(MIN_MINUTES)
    if not low <= start <= high:
        raise ValueError("Invalid memory origin")
    model.lo[index] = max(model.lo[index], (low - start) / model.units[index])
    model.hi[index] = min(model.hi[index], (high - start) / model.units[index])


def _drive(expr: str, source: str, params: dict) -> tuple[str, str]:
    """Extend a single standardized sum inside the existing nonnegative floor."""
    parser = RestrictedParser()
    tree = parser.parse(expr, location="I").tree
    floors = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.func.id == "max"
    ]
    if len(floors) != 1:
        raise ValueError("Expected one insulin floor")
    match floors[0].args:
        case [
            ast.Constant(0),
            ast.BinOp(
                ast.Constant(),
                ast.Add(),
                ast.BinOp(ast.Constant(sd), ast.Mult(), _) as scaled,
            ),
        ] if sd > 0:
            pass
        case _:
            raise ValueError("Unrecognized normalized drive")
    signals = []
    terms = [scaled.right]
    while terms:
        term = terms.pop()
        match term:
            case ast.BinOp(a, ast.Add() | ast.Sub(), b):
                terms.extend((a, b))
            case ast.BinOp(ast.Name(name), ast.Mult(), signal) if name in params:
                match signal:
                    case ast.Name("autoM0") if source == "autoM0":
                        signals.append(signal)
                    case ast.BinOp(
                        ast.BinOp(ast.Name(driver), ast.Sub(), ast.Constant()),
                        ast.Div(),
                        ast.Constant(scale),
                    ) if driver == source and driver in ("Gp", "Gt") and scale > 0:
                        signals.append(signal)
    if len(signals) != 1:
        raise ValueError("Expected exactly one direct normalized source")
    addition = parser.parse(f"{GAIN} * {STATE}", location="I").tree.body
    scaled.right = ast.BinOp(scaled.right, ast.Add(), addition)
    return ast.unparse(tree), ast.unparse(signals[0])


def child(case: tuple, source: str, minutes: float) -> tuple:
    """Attach one lag to an existing insulin drive while preserving its direct term."""
    (contract, item, rows), prior = case
    if source not in SOURCES or item["target"] != "I":
        raise ValueError("Unsupported response memory source or target")
    new = deepcopy(item)
    spec = new["spec"]
    graph, form = spec["graph"], spec["formula"]
    evidence = spec["evidence"]
    fit = prior["fit"]
    validate_formula(graph, form)
    if (
        prior["fit_ids"] != [r["trajectory_id"] for r in rows]
        or fit["graph_sha256"] != content_hash(graph)
        or fit["formula_sha256"] != content_hash(form)
        or fit["parameters"].keys() != form["parameters"].keys()
        or source not in graph["sources"]["I"]
        or source not in evidence["screen_by_target"]["I"]["terms"]
        or any(p["target"] == "I" for p in contract["required_paths"])
        or {STATE, GAIN, RATE}.intersection(graph["variable_types"])
        or {STATE, GAIN, RATE}.intersection(
            contract["external_inputs"] + contract["auxiliaries"]
        )
    ):
        raise ValueError("Different or unsupported parent graph, formula or rows")
    eq = form["equations"]
    eq["I"], signal = _drive(eq["I"], source, form["parameters"])
    # Inline the causal initial map, never using later observations or a
    # free value per trajectory. autoM0 already has a public-only initializer.
    if source == "autoM0":
        rule = graph["initializers"][source]
        if rule["mode"] != "map" or rule["state_initials"]:
            raise ValueError("Unsupported memory initial map")
        initial = form["initializers"][source]
        public = rule["public_initials"].copy()
    else:
        initial, public = signal, [source]
    graph["variable_types"][STATE] = "differential"
    graph["sources"][STATE] = sorted([source, STATE])
    graph["sources"]["I"] = sorted([*graph["sources"]["I"], STATE])
    graph["initializers"][STATE] = {
        "mode": "map",
        "public_initials": public,
        "state_initials": [],
    }
    eq[STATE] = f"exp({RATE}) * (({signal}) - {STATE})"
    form["initializers"][STATE] = initial
    form["parameters"] = extend(form["parameters"], minutes)
    evidence["memory_drivers"][STATE] = source
    evidence["screen_by_target"]["I"]["terms"].append(STATE)
    spec["family"] += "-response-memory"
    new["preflight"] = checks.preflight(contract, spec, rows)
    new["support"] = analyze_support(contract, spec, rows)
    if new["preflight"]["reasons"] or new["support"] != item["support"]:
        raise ValueError("Changed training eligibility")
    params = extend(fit["parameters"], minutes)
    nested = fit | {
        "parameters": params,
        "formula_sha256": content_hash(form),
        "graph_sha256": content_hash(graph),
        "effective_sources": _effective_sources(graph, form, params),
    }
    return (contract, new, rows), prior | {"fit": nested}
