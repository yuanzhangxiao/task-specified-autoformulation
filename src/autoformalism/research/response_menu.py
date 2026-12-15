"""Nominate nested T2 hypotheses from missed reversals on fitting events only."""

from __future__ import annotations

import ast
import itertools
from collections import defaultdict

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import double_peak as dp
from autoformalism.staged_topology import content_hash

# Exploratory filters on the noiseless panel. These are not significance tests.
MIN_FRACTION = 0.003
MIN_TREND = 0.20
MIN_UNEXPLAINED = 0.10


def witness(key: str, dose: float, duration: float, y, fitted, generated) -> dict:
    """Measure the parent at the *observed* peak times relative to its own onset."""
    values = np.asarray([y, fitted, generated], dtype=float)
    if (
        not key.startswith("train_")
        or not 0 < dose < np.inf
        or not 0 < duration < np.inf
        or values.ndim != 2
        or values.shape[1] < 3
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected aligned training signals and a positive pulse")
    y, fitted, generated = values
    entry = {"id": key, "dose": dose, "duration": duration, "missed": False}
    floor = max(dp.MIN_DROP, MIN_FRACTION * np.ptp(y))
    pair = dp.pair(y, floor=floor)
    if not pair or pair["peaks_before_main"] != 1:
        return entry | {"reason": "unresolved_reversal"}
    i, j, k = pair["minutes"]
    if y[i] <= y[0] or i <= duration:
        return entry | {"reason": "no_distinct_post_pulse_pair"}
    # A time-shifted reversal suggests retiming before adding new structure.
    # Ignore artifacts during the pulse itself on this comparison.
    end = int(np.ceil(duration))
    if dp.pair(fitted[end:], floor=floor):
        return entry | {"reason": "forecast_already_has_post_pulse_reversal"}
    z = generated - generated[0]
    return entry | {
        "turns": [i, j, k],
        "drop": pair["dip"],
        "forecast_drop": float(fitted[i] - fitted[j]),
        "missed": bool(fitted[i] <= fitted[j]),
        "driver_active": bool(z[i] > 0 and z[k] > 0),
        "delay_widths": float((i - duration) / duration),
        "per_unit": {
            phase: {
                "observed": float((y[t] - y[0]) / dose),
                "residual": float(((y[t] - y[0]) - (fitted[t] - fitted[0])) / dose),
            }
            for phase, t in (("first", i), ("main", k))
        },
    }


def _trend(groups: list[list[dict]], phase: str) -> dict:
    """Require an increasing gain and an unexplained trend across all shifts."""
    if len(groups) < 3:
        return {"request": False, "reason": "fewer_than_three_loads"}
    intervals = []
    for group in groups:
        lo = []
        for name in ("observed", "residual"):
            x = [r["per_unit"][phase][name] for r in group]
            lo.append((min(x), max(x)))
        intervals.append(lo)
    first, last = intervals[0], intervals[-1]
    scale = last[0][0]
    gain = float((last[0][0] - first[0][1]) / scale)
    error = float((last[1][0] - first[1][1]) / scale)
    rising = all(a[0][1] < b[0][0] for a, b in itertools.pairwise(intervals))
    return {
        "request": bool(rising and gain >= MIN_TREND and error >= MIN_UNEXPLAINED),
        "rising": rising,
        "gain_spread": gain,
        "unexplained_spread": error,
    }


def nominate(
    records: list[dict], *, settled: bool, available: bool, memory: bool
) -> dict:
    """One vote per load, requiring unanimous misses within each onset group."""
    groups = defaultdict(list)
    ids = set()
    for r in records:
        if r["id"] in ids or not r["id"].startswith("train_"):
            raise ValueError("Expected unique fitting events")
        ids.add(r["id"])
        groups[round(r["dose"], 6)].append(r)
    support = [g for _, g in sorted(groups.items()) if all(v["missed"] for v in g)]
    result = {
        "loads": len(groups),
        "missed_loads": len(support),
        "events": records,
        "menu": [],
    }
    if not settled:
        return result | {"reason": "check_numerics_first"}
    if not available:
        return result | {"reason": "unsupported_signal_inventory"}
    if len(support) < 2 or 2 * len(support) <= len(groups):
        return result | {"reason": "no_recurring_miss"}
    if not np.allclose([r["duration"] for r in records], records[0]["duration"]):
        return result | {"reason": "different_pulse_shapes"}
    if any(not row["driver_active"] for g in support for row in g):
        return result | {"reason": "no_consistent_positive_driver"}
    first, main = (_trend(support, k) for k in ("first", "main"))
    # A first-order relaxation to a pulse alone decays once that pulse ends.
    # A delayed first maximum merits a cascade test, not a state-count claim.
    delayed = sum(all(r["delay_widths"] >= 1 for r in g) for g in support)
    families = ["glucose", "meal2"]
    if 2 * delayed > len(support):
        families.append("meal3")
    menu = result["menu"]

    def add(family, kind, keep):
        menu.append({"family": family, "kind": kind, "gains": keep})

    add("control", "refit", [])
    if memory:
        add("interaction", "existing_memory", [1, 2])
        if first["request"] or main["request"]:
            add("interaction", "existing_quadratic", list(range(6)))
    for family in families:
        add(family, "two_components", [0, 2])
        if first["request"]:
            add(family, "transient_product", [0, 1, 2])
        if main["request"]:
            add(family, "sustained_square", [0, 2, 3])
        if first["request"] and main["request"]:
            add(family, "product_and_square", [0, 1, 2, 3])
    return result | {
        "reason": "probe_transient_and_sustained",
        "first": first,
        "main": main,
        "delayed_loads": delayed,
        "existing_memory_request": memory,
    }


def child(case: tuple, option: dict) -> tuple:
    """Materialize only requested terms, preserving the parent at zero gain."""
    family, keep = option["family"], option["gains"]
    if family == "control" and not keep:
        return dp.edit(case, "control")
    allowed = (
        ((1, 2), tuple(range(6)))
        if family == "interaction"
        else ((0, 2), (0, 1, 2), (0, 2, 3), (0, 1, 2, 3))
    )
    if tuple(keep) not in allowed or not all(type(i) is int for i in keep):
        raise ValueError("Invalid gain mask")
    inputs, prior = dp.edit(case, family)
    contract, item, rows = inputs
    spec = item["spec"]
    extension = spec["response_extension"]
    terms = extension["terms"]
    if len(keep) == len(terms):
        return inputs, prior
    formula = spec["formula"]
    parser = RestrictedParser()
    tree = parser.parse(formula["equations"]["I"], location="I").tree
    # Only the outer clip has a gain-bearing right summand.
    (outer,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.func.id == "max"
        and isinstance(node.args[1], ast.BinOp)
        and isinstance(node.args[1].op, ast.Add)
    ]
    expr = "100*(" + "+".join(f"shapeGain{i}*({terms[i]})" for i in keep) + ")"
    outer.args[1].right = parser.parse(expr, location="extension").tree.body
    rhs = ast.unparse(tree)
    extension["terms"] = [terms[i] for i in keep]
    extension["gain_indices"] = keep
    fit = prior["fit"]
    for i in set(range(len(terms))) - set(keep):
        key = f"shapeGain{i}"
        if formula["parameters"].pop(key) != 0 or fit["parameters"].pop(key) != 0:
            raise ValueError("Nonzero added gain")
    formula["equations"]["I"] = rhs
    sources = parser.parse(rhs, location="I").symbols - formula["parameters"].keys()
    if sources != set(spec["graph"]["sources"]["I"]):
        raise ValueError("Changed graph")
    fit["formula_sha256"] = content_hash(formula)
    item["preflight"] = dp.checks.preflight(contract, spec, rows)
    if item["preflight"]["reasons"] or item["support"] != dp.analyze_support(
        contract, spec, rows
    ):
        raise ValueError("Changed admission")
    return inputs, prior
