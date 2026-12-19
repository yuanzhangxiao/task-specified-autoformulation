"""Compile graph cuts and safely extend the protected public roster."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from autoformalism.research import (
    common_construction,
    input_contrast_revision,
    integrated_roster,
    joint_construction,
    specification_revision,
    trajectory_function_fitting,
)
from autoformalism.staged_topology import content_hash

from .contrasts import bounded, irredundant
from .locks import revision
from .search import Edit, Problem, search
from .topology import Clause, Fact, Graph, public_clauses

POLICY = {
    "version": "graph-roster-2",
    "width": 24,
    "seed_width": 2,
    "edit_budget": 4,
    "solutions": 4,
    "nodes": 1024,
    "allowance_sd": 0.01,
}


def constructor_id() -> str:
    return content_hash(
        [POLICY, revision("pool", "topology", "contrasts", "evidence", "search")]
    )


@dataclass(frozen=True)
class Constraints:
    required: tuple[Clause, ...]
    forbidden: frozenset[Fact]
    panel: dict

    def missing(self, graph: Graph) -> tuple[Clause, ...]:
        facts = graph.support(frozenset(f.target for c in self.required for f in c))
        return tuple(c for c in self.required if not c & facts)

    def admissible(self, g: Graph) -> bool:
        return Problem(g, (), self.required, self.forbidden).eligible(g)


def compile_cuts(contract: dict, train: list[dict]) -> Constraints:
    """This is a training sensitivity setting, never a measurement guarantee."""
    required, forbidden = public_clauses(contract)
    if contract["initialization_mode"] not in specification_revision.SHARED:
        raise ValueError("Unsupported preparation")
    error = {
        n: POLICY["allowance_sd"]
        * float(np.std(np.concatenate([r["targets"][n] for r in train])))
        for n in contract["targets"]
    }
    witnesses = bounded(train, error)
    hard = irredundant(required + tuple(w.clause for w in witnesses))
    return Constraints(
        hard,
        forbidden,
        {
            "public": [sorted(c) for c in required],
            "banned": sorted(forbidden),
            "training_sensitivity_only": error,
            "witnesses": [w.report() for w in witnesses],
            "cuts": [sorted(c) for c in hard],
        },
    )


def _options(
    graph: Graph, train: list[dict], contract: dict
) -> tuple[tuple[Edit, ...], list[dict]]:
    """Add a direct edge or a first-order memory to a receiving equation."""
    options, records = [], []
    endpoints = contract["targets"]
    signals = train[0]["inputs"] | train[0]["auxiliaries"]
    reserved = set(signals) | {s for e in graph.edges for s in e} | set(graph.states)
    variable = sorted(
        s
        for s in signals
        if len({v for r in train for v in (r["inputs"] | r["auxiliaries"])[s]}) > 1
    )
    for y in sorted(endpoints):
        for u in variable:
            first = {(r["inputs"] | r["auxiliaries"])[u][0] for r in train}
            baseline = first.pop() if len(first) == 1 else 0.0
            for form in ("direct", "filtered"):
                if form == "direct" and (u, y) in graph.edges:
                    continue
                label = f"step_{len(options)}"
                while label in reserved:
                    label += "x"
                reserved.add(label)
                if form == "direct":
                    action = Edit(label, Graph(edges=frozenset({(u, y)})))
                else:
                    delta = Graph(
                        frozenset({label}),
                        frozenset({(u, label), (label, label), (label, y)}),
                    )
                    action = Edit(label, delta, 2, frozenset({label}))
                options.append(action)
                records.append(
                    {
                        "driver": u,
                        "target": y,
                        "baseline": float(baseline),
                        "form": form,
                    }
                )
    # A different measured start can propagate through the evolving state,
    # or through an independently decaying record of the starting value.
    # The latter is only permitted for causal maps, never common preparation.
    for u in sorted(endpoints):
        starts = [r["targets"][u][0] for r in train]
        if max(starts) == min(starts):
            continue
        for y in sorted(endpoints):
            if y == u:
                continue
            step = {"driver": u, "target": y, "baseline": float(np.median(starts))}
            if {u, y} <= graph.states and (u, y) not in graph.edges:
                options.append(
                    Edit(f"cross_{len(options)}", Graph(edges=frozenset({(u, y)})))
                )
                records.append(step | {"form": "direct"})
            if contract["initialization_mode"] == "shared_causal_initialization":
                label = f"start_{len(options)}"
                while label in reserved:
                    label += "x"
                reserved.add(label)
                delta = Graph(
                    frozenset({label}),
                    frozenset({(label, label), (label, y)}),
                    frozenset({(u, label)}),
                )
                options.append(Edit(label, delta, 2, frozenset({label})))
                records.append(step | {"form": "initial"})
    return tuple(options), records


def _initial_memory(spec: dict, step: dict, names: set[str], train: list[dict]) -> dict:
    """Nest the original equation at zero gain and expose a causal initial map."""
    child = deepcopy(spec)
    g, formula = child["graph"], child["formula"]
    u, y = step["driver"], step["target"]
    prefix = "initialEdit"
    reserved = names | set(g["sources"]) | set(formula["parameters"])
    while any(n.startswith(prefix) for n in reserved):
        prefix += "x"
    state, rate, gain = prefix + "Z", prefix + "LogRate", prefix + "Gain"
    g["variable_types"][state] = "differential"
    g["initializers"][state] = {
        "mode": "map",
        "public_initials": [u],
        "state_initials": [],
    }
    g["sources"][state] = [state]
    g["sources"][y] = sorted([*g["sources"][y], state])
    formula["initializers"][state] = f"{u}-({step['baseline']})"
    formula["equations"][state] = f"-exp({rate})*{state}"
    formula["equations"][y] += f"+{gain}*{state}"
    span = float(np.median([r["time"][-1] - r["time"][0] for r in train]))
    formula["parameters"].update({rate: float(np.log(4 / span)), gain: 0.0})
    child["formula"] = trajectory_function_fitting.validate_formula(g, formula)
    child["revision"] = step | {"free": [rate, gain]}
    return child


def _extend(
    spec: dict, contract: dict, train: list[dict], constraints: Constraints
) -> tuple[list[dict], dict]:
    """Use exact graph completion to nominate unfitted nested alternatives."""
    graph = Graph.from_spec(spec)
    edits, record = _options(graph, train, contract)
    p = Problem(graph, edits, constraints.required, constraints.forbidden)

    def minimal(picked, _remaining):
        # Once a chosen edit is redundant, it remains so in every feasible
        # extension. Prohibitions can only become harder as edges are added.
        return not any(
            p.eligible(p.graph(picked[:i] + picked[i + 1 :]))
            for i in range(len(picked))
        )

    result = search(
        p,
        keep=POLICY["solutions"],
        nodes=POLICY["nodes"],
        budget=POLICY["edit_budget"],
        can_complete=minimal,
    )
    names = set(train[0]["inputs"] | train[0]["auxiliaries"] | train[0]["covariates"])
    candidates, traces = [], []
    for solution in result.solutions:
        proposed = spec
        path = [record[i] for i in solution.picked]
        trace = {"steps": path, "cost": solution.cost, "reasons": []}
        traces.append(trace)
        for step in path:
            if step["form"] == "initial":
                proposed = _initial_memory(proposed, step, names, train)
                continue
            proposed = input_contrast_revision.edit(
                proposed,
                proposed["formula"],
                step | {"status": "revise"},
                step["form"],
                names,
            )
        if not constraints.admissible(Graph.from_spec(proposed)):
            raise ValueError("Realized graph did not match the proposed repair")
        problems = common_construction.preflight(contract, proposed, train)["reasons"]
        trace["reasons"] = problems + integrated_roster.forbidden_uses(
            contract, proposed
        )
        if not trace["reasons"]:
            proposed["construction_edits"] = path
            trace["spec_sha256"] = content_hash(proposed)
            candidates.append(proposed)
    return candidates, {
        "status": result.status,
        "frontier": result.frontier,
        "work": result.work,
        "solutions": traces,
    }


def generate(plan: dict, train: list[dict], limit: int) -> dict:
    """Keep qualifying incumbents. Repair or replace deficient seeds before fitting.

    Retain the original contract even if witnesses disagree. A zero-width result
    means abstention within this family and budget, never global infeasibility.
    """
    if type(limit) is not int or not 1 <= limit <= POLICY["width"]:
        raise ValueError("Invalid parent budget")
    constraints = compile_cuts(plan["original"], train)
    first = joint_construction.generate(plan, train, min(limit, POLICY["seed_width"]))
    extra = joint_construction.generate(plan, train, POLICY["width"])
    full = {}
    for batch in (first, extra):
        for spec, meta in zip(batch["candidates"], batch["provenance"], strict=True):
            full.setdefault(meta["spec_sha256"], (spec, meta))
    audit = []
    nominees = []
    assigned = set()
    for k, (spec, meta) in enumerate(full.values()):
        graph = Graph.from_spec(spec)
        entry = {
            "index": k,
            "key": meta["spec_sha256"],
            "unsatisfied": [sorted(c) for c in constraints.missing(graph)],
            "structurally_eligible": constraints.admissible(graph),
        }
        audit.append(entry)
        if entry["structurally_eligible"]:
            nominees.append((k, 0, spec, meta))
        elif k < POLICY["seed_width"] and not plan["original"].get("balance"):
            repairs, entry["completion"] = _extend(
                spec, plan["original"], train, constraints
            )

            def signature(model):
                return tuple(
                    (step["driver"], step["target"], step["form"])
                    for step in model["construction_edits"]
                )

            if repairs:
                repairs.sort(key=lambda r: signature(r) in assigned)
                assigned.add(signature(repairs[0]))
            for j, r in enumerate(repairs):
                nominees.append(
                    (
                        k,
                        j + 1,
                        r,
                        {
                            "origin": "graph_completion",
                            "parent": entry["key"],
                            "spec_sha256": content_hash(r),
                            "missing_effects": [],
                        },
                    )
                )
    # Preserve a primary fitting slot per seed before extra alternatives.
    order = sorted(nominees, key=lambda x: (x[1] > 1, x[0], x[1]))
    selected = {}
    for _k, _j, s, m in order:
        selected.setdefault(m["spec_sha256"], (s, m))
    shortlist = list(selected.values())[:limit]
    return first | {
        "candidates": [s for s, m in shortlist],
        "provenance": [m for s, m in shortlist],
        "graph_screen": constraints.panel
        | {
            "pool": audit,
            "policy": POLICY,
            "seed_ids": [m["spec_sha256"] for m in first["provenance"]],
        },
    }
