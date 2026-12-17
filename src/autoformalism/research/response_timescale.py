"""One nested response-rate edit for a forced relaxation equation."""

from __future__ import annotations

import ast
import math
from copy import deepcopy

import numpy as np

from autoformalism.fitting.casadi_initializer import _DIVISION_EPSILON
from autoformalism.research import (
    common_input_revision,
    decay_revision,
    discovery_checks,
    integrated_roster,
    specification_revision,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.structural_span import Family


def _relaxation(term: ast.expr, target: str, driver: str) -> tuple[str, float] | None:
    """Require exactly exp(k)/scale * (F - y), with no y or u inside F."""
    match term:
        case ast.BinOp(rate, ast.Mult(), ast.BinOp(drive, ast.Sub(), ast.Name(y))):
            if y != target or any(
                isinstance(n, ast.Name) and n.id in {target, driver}
                for n in ast.walk(drive)
            ):
                return None
        case _:
            return None
    scale = 1.0
    if isinstance(rate, ast.BinOp) and isinstance(rate.op, ast.Div):
        if (
            not isinstance(rate.right, ast.Constant)
            or rate.right.value < _DIVISION_EPSILON
        ):
            return None
        scale, rate = float(rate.right.value), rate.left
    match rate:
        case ast.Call(ast.Name("exp"), [ast.Name(k)], []):
            return k, scale
        case _:
            return None


def _recognize(
    family: Family, target: str, driver: str
) -> tuple[str, str, float] | None:
    """Recognize one bare gain times the raw driver, with no other gain uses."""
    tree = family.equations[target]
    if not isinstance(tree, ast.BinOp) or not isinstance(tree.op, ast.Add):
        return None
    for gain, (name, node) in decay_revision._terms(family, driver).items():
        if name != target or node not in (tree.left, tree.right):
            continue
        # The shared detector also accepts normalized and negated terms.
        # Here the compensating coefficient must be the exact multiplier.
        signal = (
            node.right
            if isinstance(node.left, ast.Name) and node.left.id == gain
            else node.left
        )
        factor = node.left if signal is node.right else node.right
        if not isinstance(factor, ast.Name) or factor.id != gain:
            continue
        if (
            isinstance(signal, ast.BinOp)
            and isinstance(signal.op, ast.Sub)
            and isinstance(signal.right, ast.Constant)
            and signal.right.value == 0
        ):
            signal = signal.left
        if not isinstance(signal, ast.Name) or signal.id != driver:
            continue
        block = _relaxation(
            tree.left if tree.right is node else tree.right, target, driver
        )
        if block and block[0] in family.parameters:
            return gain, *block
    return None


def _seed(train: list[dict], pair: dict) -> float | None:
    """Use the first observed e-fold after the peak as a starting value only."""
    driver, target = pair["driver"], pair["target"]
    if not any(
        all(entry[k] == pair[k] for k in ("on", "off", "start"))
        for entry in common_input_revision.schedule_pairs(train, driver)
    ):
        return None
    by_id = {r["trajectory_id"]: r for r in train}
    if [k for k, r in by_id.items() if any(r["inputs"][driver])] != [pair["on"]]:
        return None
    on, off = by_id[pair["on"]], by_id[pair["off"]]
    y = np.subtract(on["targets"][target], off["targets"][target])
    t = np.asarray(on["time"])
    start = pair["start"]
    peak = start + int(np.argmax(abs(y[start:])))
    if pair["observed"] != y[peak] or pair["peak_time"] != t[peak] or not y[peak]:
        return None
    end = np.flatnonzero(on["inputs"][driver])[-1]
    after = np.flatnonzero(
        (np.arange(len(t)) > max(peak, end)) & (y / y[peak] <= math.exp(-1))
    )
    if not len(after):
        return None
    # A starting decay time shorter than a whole knot interval may be stiff.
    dt = max(float(np.max(np.diff(row["time"]))) for row in train)
    return -math.log(max(dt, float(t[after[0]] - t[peak])))


def active(child: dict, params: dict) -> bool:
    """Check the fitted added path. Timing accuracy needs a separate replay."""
    meta = child["revision"]
    try:
        p = solver.validate_formula(
            child["graph"], child["formula"] | {"parameters": params}
        )["parameters"]
        rate = math.exp(p[meta["rate_parameter"]])
        shared = math.exp(p[meta["shared_rate_parameter"]]) / meta["shared_scale"]
    except (ValueError, OverflowError, ZeroDivisionError, KeyError):
        return False
    coefficient = p[meta["gain"]] * (shared - rate)
    if not (
        0 < shared < math.inf
        and 0 < rate < math.inf
        and 0 < abs(coefficient) < math.inf
        and not math.isclose(shared, rate, rel_tol=1e-8)
    ):
        return False
    edges = solver._effective_sources(child["graph"], child["formula"], p)
    state, driver = meta["state"], meta["driver"]
    return {driver, state} <= set(edges[state]) and {driver, state} <= set(
        edges[meta["target"]]
    )


def propose(
    contract: dict, spec: dict, train: list[dict], params: dict, pair: dict
) -> dict | None:
    """Split the direct pulse timescale without changing other forcing terms.

    For y' = r*(F - y) + g*u, add z' = u - h*z with z(0) = 0 and
    add g*(r-h)*z to y'. Then (y-g*z)' = r*(F-(y-g*z)), including when
    F receives feedback through other states. The parent is nested at h=r.
    With all parent parameters fixed, all zero-driver events are preserved.
    """
    driver, target = pair["driver"], pair["target"]
    if (
        contract["mode"] not in {"system", "scalar"}
        or contract.get("initialization_mode") not in specification_revision.SHARED
        or contract.get("balance")
        or contract.get("removal")
        or driver not in contract["external_inputs"]
        or target not in contract["targets"]
        or spec["graph"]["variable_types"].get(target) != "differential"
        or not pair["mandatory"]
        or not pair["informative"]
        or pair["adequate"]
    ):
        return None
    family = Family(spec, contract["targets"])
    match = _recognize(family, target, driver)
    if match is None:
        return None
    gain, shared, scale = match
    initial = _seed(train, pair)
    if initial is None:
        return None
    state, rate = decay_revision._fresh_names(contract, family)
    graph = deepcopy(spec["graph"])
    formula = solver.validate_formula(graph, spec["formula"] | {"parameters": params})
    graph["variable_types"][state] = "differential"
    graph["initializers"][state] = {"mode": "value", "scope": "shared_training"}
    graph["sources"][state] = sorted([driver, state])
    graph["sources"][target] = sorted([*graph["sources"][target], state])
    formula["initializers"][state] = "0"
    formula["parameters"][rate] = initial
    formula["equations"][state] = f"{driver}-exp({rate})*{state}"
    formula["equations"][target] = (
        f"({ast.unparse(family.equations[target])})"
        f"+{gain}*(exp({shared})/{scale!r}-exp({rate}))*{state}"
    )
    try:
        formula = solver.validate_formula(graph, formula)
    except ValueError:
        return None
    child = {
        "graph": graph,
        "formula": formula,
        "evidence": decay_revision._bindings(contract, spec),
        "revision": {
            "form": "response_timescale",
            "state": state,
            "rate_parameter": rate,
            "shared_rate_parameter": shared,
            "shared_scale": scale,
            "gain": gain,
            "driver": driver,
            "target": target,
            "free": [rate, gain],
        },
    }
    if (
        integrated_roster.forbidden_uses(contract, child)
        or not discovery_checks.structure(contract, child, graph["sources"])["valid"]
    ):
        return None
    return child
