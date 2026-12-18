"""Nested one-gain hypotheses from an equation's existing live dependencies.

At zero gain the added summand vanishes identically. A new memory, if any,
then has no path back to the parent. These are directions to *test*. They
carry no claim of improvement, identifiability or scientific admissibility.
"""

from __future__ import annotations

import re
from copy import deepcopy
from itertools import combinations

import numpy as np

from autoformalism.research import equation_scopes, fit_contrasts
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.staged_topology import content_hash


def _names(used: set[str]) -> tuple[str, str]:
    """Append the gain after all old keys so seeded starts stay aligned."""
    gain = "zzProposalGain"
    while gain <= max(used, default=""):
        gain = "z" + gain
        if len(gain) > 128:
            raise ValueError("No safe trailing gain name")
    state = "zzProposalMemory"
    while state in used or f"state0_{state}" in used:
        state += "x"
        if len(state) > 121:
            raise ValueError("No safe memory name")
    return gain, state


def _check(packet: dict, receiver: str, rows: list) -> list[str]:
    """Validate the parent vector, graph and training roles before extending it."""
    spec, contract, fit = packet["spec"], packet["contract"], packet["fit"]
    scopes = equation_scopes.describe(spec, fit, [])
    if scopes["status"] != "ready" or receiver not in scopes["equations"]:
        raise ValueError("Unverified parent or missing receiver")
    support = analyze_support(contract, spec, packet["train"])
    supplied = rows[0].inputs | rows[0].auxiliaries | rows[0].covariates
    equations = scopes["equations"]
    if (
        set(contract.get("auxiliaries", [])) != rows[0].auxiliaries.keys()
        or set(contract.get("fixed_covariates", [])) != rows[0].covariates.keys()
        or fit["scales"].keys() != rows[0].targets.keys()
        or supplied.keys() & (equations.keys() | fit["parameters"].keys())
        or any(fit["parameters"][k] != v for k, v in support["fixed"].items())
        or any(
            set(eq["sources"]) - equations.keys() - supplied.keys()
            for eq in equations.values()
        )
    ):
        raise ValueError("Inconsistent training roles or frozen coordinates")
    if (
        contract.get("balance")
        or contract.get("mode") in ("transfer", "isolated")
        or spec["evidence"].get("transfer")
        or not equations[receiver]["targets"]
    ):
        # An unrestricted additive correction can destroy a storage balance.
        return []
    sources = sorted(
        set(equations[receiver]["active_sources"]) - rows[0].covariates.keys()
    )
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,127}", n) for n in sources):
        raise ValueError("Invalid source identifier")
    return sources


def _signals(packet: dict, rows: list, sources: list[str]) -> dict[str, str]:
    """Freeze units from the finer training replay, including hidden variables.

    Center at the median initial level and divide by maximum excursion. No
    target measurements after time zero are fed back into the equations.
    """
    spec, fit = packet["spec"], packet["fit"]
    curves = fit_contrasts._checked_replay(rows, packet["curves"], fit["scales"])
    _, finer = solver.replay_grid(fit.get("rk4_substeps", 2))
    names = sorted(spec["graph"]["variable_types"])
    model = solver._Rollout(spec["graph"], spec["formula"], names, finer)
    records = [model.record(r) for r in rows]
    values = model.run(records, [fit["parameters"][k] for k in model.parameters])
    signals = {n: [] for n in sources}
    for r, (y, _), curve in zip(rows, values, curves, strict=True):
        if any(
            not np.array_equal(y[names.index(k)], v)
            for k, v in curve["predicted"].items()
        ):
            raise ValueError("Finer parent replay differs from supplied predictions")
        env = r.inputs | r.auxiliaries | dict(zip(names, y, strict=True))
        for n in sources:
            signals[n].append(env[n])
    result = {}
    for name, traces in signals.items():
        center = float(np.median([x[0] for x in traces]))
        scale = float(np.max(abs(np.concatenate(traces) - center)))
        if 1e-10 <= scale <= 1e12 and abs(center) <= 1e12:
            result[name] = f"(({name}-({center}))/{scale})"
    return result


def _protected(packet: dict, receiver: str) -> set[str]:
    """Avoid overwriting a required constant leading gain with curvature."""
    assignments = {
        a["requirement_id"]: a["memory_states"]
        for a in packet["spec"]["evidence"].get("assignments", [])
    }
    protected = set()
    for rule in packet["contract"].get("directions", []):
        if rule.get("target") == receiver and rule.get("expected_sign"):
            protected.add(rule["driver"])
            protected.update(assignments.get(rule["id"], []))
    return protected


def _child(packet: dict, gain: str, term: str, drive: str, meta: dict) -> dict:
    """Add one outer signed gain and, optionally, one parameter-free filter."""
    spec = deepcopy(packet["spec"])
    graph, formula = spec["graph"], spec["formula"]
    receiver, state = meta["receiver"], meta["state"]
    if state:
        (source,) = meta["sources"]
        graph["variable_types"][state] = "differential"
        graph["initializers"][state] = {
            "mode": "map",
            "public_initials": [],
            "state_initials": [],
        }
        graph["sources"][state] = sorted((source, state))
        graph["sources"][receiver] = [*graph["sources"][receiver], state]
        formula["initializers"][state] = "0"
        formula["equations"][state] = f"({drive}-{state})/{meta['timescale']}"
        spec["evidence"].setdefault("memory_drivers", {})[state] = source
    old = formula["equations"][receiver]
    formula["equations"][receiver] = f"({old})+{gain}*({term})"
    formula["parameters"][gain] = 0.0
    spec["formula"] = solver.validate_formula(graph, formula)
    return meta | {
        "gain": gain,
        "spec": spec,
        "parameters": packet["fit"]["parameters"] | {gain: 0.0},
    }


def menu(packet: dict, receiver: str) -> list[dict]:
    """Offer bounded curvature, pairwise modulation and first-order memory.

    The time constant is the geometric mean of sample spacing and duration,
    floored at the longest sample interval to keep the new filter resolved.
    Once selected, all constants are frozen for subsequent replay.
    """
    rows = sorted(solver._rows(packet["train"], "train"), key=lambda r: r.trajectory_id)
    sources = _check(packet, receiver, rows)
    if not sources:
        return []
    signals = _signals(packet, rows, sources)
    first = rows[0]
    gain, state = _names(
        packet["spec"]["graph"]["variable_types"].keys()
        | packet["fit"]["parameters"].keys()
        | first.inputs.keys()
        | first.auxiliaries.keys()
        | first.covariates.keys()
    )
    dt = np.concatenate([np.diff(r.time) for r in rows])
    duration = np.median([r.time[-1] - r.time[0] for r in rows])
    tau = float(max(dt.max(), np.sqrt(np.median(dt) * duration)))
    candidates = []

    def add(kind: str, drivers: list[str], term: str) -> None:
        meta = {
            "id": ":".join([kind, receiver, *drivers]),
            "kind": kind,
            "receiver": receiver,
            "sources": drivers,
            "state": state if kind == "memory" else None,
            "timescale": tau if kind == "memory" else None,
        }
        candidates.append(_child(packet, gain, term, signals[drivers[0]], meta))

    ordinary = sorted(signals.keys() - _protected(packet, receiver))
    for name in ordinary:
        add("curvature", [name], f"tanh({signals[name]})**2")
    for a, b in combinations(ordinary, 2):
        add("interaction", [a, b], f"tanh({signals[a]})*tanh({signals[b]})")
    if 1e-10 <= tau <= 1e12:
        for name in signals:
            add("memory", [name], state)
    return candidates


def verify(packet: dict, edit: dict) -> None:
    """Require exact reconstruction, including the fixed filter and zero gain."""
    expected = menu(packet, edit["receiver"])
    if not any(content_hash(c) == content_hash(edit) for c in expected):
        raise ValueError("Edit differs from the nested parent decomposition")
