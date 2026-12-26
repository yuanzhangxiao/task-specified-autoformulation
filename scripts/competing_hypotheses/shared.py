"""Find missing input history shared by opposing hypotheses on a fitting half.

A reversal under identical controls rules out memory confined to a scalar
endpoint under the assumptions of pathway_assessment.crossing. The extra
term is only a candidate response. The evidence does not identify its shape.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from autoformalism.research import formal_task as ft
from scripts.graph_release import contrasts
from scripts.graph_release.topology import Graph
from scripts.pathway_assessment import crossing

from . import bounds, grammar
from .generation import Hypothesis

Port = tuple[str, str, str]


def implemented(p: grammar.Program) -> set[Port]:
    """Only continuous linear ports with exact propagation through the solver."""
    valid: set[Port] = set()
    for law in p.task.mechanisms:
        if isinstance(law, ft.Removal):
            valid.update(
                ("", s, law.source)
                for s in grammar.cascade(p.task, law).shared
                if s != "@constant"
            )
        if isinstance(law, ft.Balance):
            valid.update(
                (str(i), u.transport, law.target)
                for i, u in enumerate(grammar.bindings(p.task, law))
            )
    return valid


def additions(
    p: grammar.Program, fit: list[dict]
) -> tuple[frozenset[Port], list[dict]]:
    """Record each proposal, including any evidence we could not act on."""
    zeros = dict.fromkeys(p.task.names("targets"), 0.0)
    if len(fit) < 2:
        return frozenset(), []
    floor = zeros.copy()
    for w in contrasts.bounded(fit, zeros):
        if not w.clause:
            floor[w.target] = max(floor[w.target], bounds.margin(w))
    groups: dict[str, list[Hypothesis]] = defaultdict(list)
    for h in p.bank:
        if not h.fails:
            groups[h.choice.get("binding", "")].append(h)
    valid = implemented(p)
    changes = set()
    audit = []
    for w in crossing.bounded(fit, zeros):
        item = {"reversal": w.report(), "floor": floor[w.target]}
        if len(w.clause) != 1:
            audit.append(dict(item, action="ambiguous_source"))
            continue
        x, y, _ = next(iter(w.clause))
        for assignment, bank in sorted(groups.items()):
            port = (assignment, x, y)
            if bounds.margin(w) <= floor[y]:
                action = "within_matched_control_gap"
            elif any(w.clause & h.graph.support(frozenset({y})) for h in bank):
                action = "already_available"
            elif not any((x, y) in h.graph.edges and y in h.graph.states for h in bank):
                action = "no_direct_differential_port"
            elif port not in valid:
                action = "unsupported_operator"
            else:
                changes.add(port)
                action = "add_filter"
            audit.append(dict(item, port=port, action=action))
    return frozenset(changes), audit


def edited(p: grammar.Program, ports: frozenset[Port]) -> grammar.Program:
    """Install the new edges on both sides. Never repair away a tested claim."""
    if not ports <= implemented(p):
        raise ValueError("Unsupported port")
    if not ports:
        return p
    endpoints = frozenset(f.target for r in p.requirements for f in r.facts)

    def revise(h):
        g = h.graph
        for assignment, x, y in sorted(ports):
            if h.choice.get("binding", "") != assignment or (x, y) not in g.edges:
                continue
            z = f"@history/{x}/{y}"
            edges = {(x, z), (z, y)}
            if h.choice.get("slow") == "parallel":
                if (x, "@parallel") not in g.edges:
                    raise ValueError("Unmatched shared drive")
                edges.add((z, "@parallel"))
            g = g | Graph(frozenset({z}), frozenset(edges))
        facts = g.support(endpoints)
        if any((r.facts & h.facts) != (r.facts & facts) for r in p.requirements):
            raise ValueError("The shared edit changed an assessed requirement")
        return replace(h, graph=g, facts=facts)

    return replace(p, bank=tuple(revise(h) for h in p.bank))
