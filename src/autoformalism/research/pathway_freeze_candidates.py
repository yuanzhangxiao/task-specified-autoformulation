"""Construct public pathway hypotheses before ranking their equation supports."""

from __future__ import annotations

from functools import cache
from itertools import islice, pairwise, product

import numpy as np

from autoformalism.expressions import ValidationContext
from autoformalism.research import freeze_candidates as equations
from autoformalism.research import public_signal_equations as scalar
from autoformalism.research.preproposal_complete_graphs import pathway_options
from autoformalism.research.preproposal_observed_gate import check_bound_memories
from autoformalism.research.preproposal_topology import InventoryTopology
from autoformalism.research.t2_breadth import Component, check_topology
from autoformalism.schemas.staged_topology import (
    PublicScientificBrief,
    PublicVariable,
    ScientificRequirement,
)


def _brief(contract: dict) -> tuple[ValidationContext, PublicScientificBrief]:
    """Bind public endpoint pairs to the staged graph checker."""
    context = ValidationContext(
        targets=contract["targets"],
        external_inputs=contract["external_inputs"],
        auxiliaries=contract["auxiliaries"],
    )
    statements = {r["id"]: r["text"] for r in contract["requirements"]}
    requirements = []
    for rid in statements:
        paths = [r for r in contract["required_paths"] if r["requirement_id"] == rid]
        if not paths:
            continue
        drivers = sorted({r["source"] for r in paths})
        targets = sorted({r["target"] for r in paths})
        kinds = {r["kind"] for r in paths}
        endpoints = {(r["source"], r["target"]) for r in paths}
        if len(kinds) != 1 or endpoints != set(product(drivers, targets)):
            raise ValueError(
                f"{rid}: expected one pathway kind across its endpoint pairs"
            )
        requirements.append(
            ScientificRequirement(
                id=rid,
                public_requirement=statements[rid],
                drivers=drivers,
                targets=targets,
                requires_dynamic_memory=kinds == {"delayed_path"},
            )
        )
    brief = PublicScientificBrief(
        scientific_context="\n".join(statements.values())
        or "Public channel inventory.",
        public_variables=tuple(
            PublicVariable(name=n, data_role=role)
            for names, role in (
                (context.targets, "target"),
                (context.auxiliaries, "auxiliary"),
                (context.external_inputs, "external_input"),
            )
            for n in names
        ),
        requirements=tuple(requirements),
    )
    return context, brief


def audit_routes(contract: dict, candidate: dict) -> dict:
    """Verify the effective equations still instantiate the reserved pathway edges."""
    description = equations.describe(candidate)
    graph = description["rhs_sources"]
    # An input may occur in both a dynamic term and an instantaneous readout shift.
    # If fitting zeros the former, the latter cannot certify the reserved rate edge.
    rate_terms = {
        target: [term for term in terms if term["kind"] != "increment"]
        for target, terms in candidate["terms"].items()
    }
    rate_sources = equations.describe(candidate | {"terms": rate_terms})["rhs_sources"]
    routes = candidate.get("pathway_routes", [])
    violations = []
    context, brief = _brief(contract)
    actual = InventoryTopology(
        hypothesis="Compiled continuous-time candidate.",
        components=tuple(
            Component(name=n, kind="dynamic", role=n, sources=s)
            for n, s in graph.items()
        ),
    )
    required = {r.id: r for r in brief.requirements}
    actual_pairs = [
        (r["requirement_id"], r["path"][0], r["path"][-1])
        for r in routes
        if len(r["path"]) >= 2
    ]
    required_pairs = [
        (r["requirement_id"], r["source"], r["target"])
        for r in contract["required_paths"]
    ]
    if sorted(actual_pairs) != sorted(required_pairs):
        violations.append("Missing or duplicate declared pathway")
    bindings = []
    for row in routes:
        rid, path = row["requirement_id"], row["path"]
        rule = required.get(rid)
        if (
            not rule
            or len(path) < 2
            or path[0] not in rule.drivers
            or path[-1] not in rule.targets
        ):
            violations.append(f"{rid}: declared pathway endpoints differ")
            continue
        if len(path) != len(set(path)):
            violations.append(f"{rid}: pathway repeats a node")
        if rule.requires_dynamic_memory:
            memories = set(path[1:-1]) & set(description["latent_states"])
            if not memories:
                violations.append(f"{rid}: no distinct assigned memory")
            bindings.append({"requirement_id": rid, "memory_states": sorted(memories)})
        for source, receiver in pairwise(path):
            if source not in rate_sources.get(receiver, ()):
                violations.append(
                    f"{rid}: missing reserved edge {source} -> {receiver}"
                )
    try:
        check_topology(actual, context, brief)
        check_bound_memories(graph, set(graph), brief, bindings)
    except ValueError as exc:
        violations.append(str(exc))
    return {
        "valid": not violations,
        "violations": violations,
        "routes": routes,
        "unbound_requirement_ids": sorted(
            {r["id"] for r in contract["requirements"]} - required.keys()
        ),
    }


def _memory(rows: list[dict], name: str, driver: str, receiver: str) -> dict:
    """Use the same training-only filter parameterization as the memory revision."""
    reference = np.median([(r["supplied"] | r["targets"])[driver][0] for r in rows])
    duration = np.median([r["time"][-1] - r["time"][0] for r in rows])
    return {
        "name": name,
        "driver": driver,
        "receiver": receiver,
        "tau": float(duration) / 10,
        "center": float(reference),
    }


def nominate(
    rows: list[dict],
    contract: dict,
    *,
    max_terms: int = 4,
    finalists: int = 2,
    allow_increments: bool = False,
    max_route_plans: int = 64,
) -> list[dict]:
    """Shortlist one best support per wiring before taking another from a wiring.

    A resolved delayed clause reserves an explicit first-order intermediate;
    the joint numerical compiler supports one such latent. Each ordinary clause
    can enter directly or through a generated public target or the same latent.
    A missing or rank-deficient required source cannot be silently dropped.
    """
    targets, names = equations._inventory(rows)
    if targets != sorted(contract["targets"]) or names != sorted(
        contract["external_inputs"] + contract["auxiliaries"]
    ):
        raise ValueError("Training and public inventories differ")
    if min(max_terms, finalists, max_route_plans) < 1:
        raise ValueError("Positive construction limits required")
    rules = contract["required_paths"]
    if not rules:
        return equations.nominate(
            rows,
            contract["units"],
            max_terms=max_terms,
            finalists=finalists,
            allow_increments=allow_increments,
        )
    state = "z"
    while state in targets + names:
        state += "_"
    nodes = set(targets) | {state}
    menu = []
    for rule in rules:
        delayed = rule["kind"] == "delayed_path"
        paths = pathway_options(
            rule["source"], rule["target"], nodes, nodes, memory=delayed
        )
        if delayed:
            paths = [p for p in paths if p[1:-1] == (state,)]
        menu.append(paths)

    @cache
    def supports(target, sources, memory_link):
        memory = _memory(rows, state, *memory_link) if memory_link else None
        channels = sorted(set(names + targets) - {target})
        terms = scalar._grammar(
            target, channels, contract["units"], allow_increments=False
        )
        if memory:
            terms.append(scalar.Term("level", (state,)))
        if allow_increments:
            terms.extend(scalar.Term("increment", (s,)) for s in names)
        design, delta = equations._training_design(rows, target, terms, memory)
        ranked, _ = scalar._shortlist(
            design, delta, terms, max_terms, finalists, required_sources=sources
        )
        scale = max(float(np.mean(delta**2)), 1e-24)
        return [
            (r["weak_rmse"] ** 2 / scale, [equations._item(t) for t in r["terms"]])
            for r in ranked
        ]

    by_route = []
    for paths in islice(product(*menu), max_route_plans):
        # A single initialized filter has one particular driver and receiver.
        links = {(p[0], p[-1]) for p in paths if state in p[1:-1]}
        if len(links) > 1:
            continue
        link = next(iter(links), None)
        memory = _memory(rows, state, *link) if link else None
        incoming = {t: set() for t in targets}
        for path in paths:
            for source, receiver in pairwise(path):
                if receiver in incoming:
                    incoming[receiver].add(source)
        choices = [(0.0, {})]
        for t in targets:
            ranked = supports(
                t, frozenset(incoming[t]), link if state in incoming[t] else None
            )
            choices = sorted(
                [
                    (score + loss, eq | {t: terms})
                    for score, eq in choices
                    for loss, terms in ranked
                ],
                key=lambda item: item[0],
            )[:finalists]
        group = []
        for score, terms in choices:
            candidate = {
                "targets": targets,
                "supplied": names,
                "terms": terms,
                "memory": memory,
                "interval_score": score,
                "fitted": False,
                "pathway_routes": [
                    {"requirement_id": r["requirement_id"], "path": list(p)}
                    for r, p in zip(rules, paths, strict=True)
                ],
            }
            candidate["id"] = equations._id(candidate)
            if audit_routes(contract, candidate)["valid"]:
                group.append(candidate)
        by_route.append(group)
    selected = {}
    for rank in range(finalists):
        frontier = sorted(
            (group[rank] for group in by_route if rank < len(group)),
            key=lambda c: (c["interval_score"], c["id"]),
        )
        for candidate in frontier:
            selected.setdefault(candidate["id"], candidate)
            if len(selected) == finalists:
                return list(selected.values())
    return list(selected.values())
