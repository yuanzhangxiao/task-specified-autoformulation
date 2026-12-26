"""Separate logical dependence from absence of an isolated rival in the search."""

from __future__ import annotations

from collections.abc import Sequence

from scripts.graph_release.causal_assess import closed
from scripts.pathway_assessment.specification import Obligation


def forced_by(rule: Obligation, rules: Sequence[Obligation]) -> tuple[str, ...]:
    """Return sufficient premises in a simple reachability relaxation.

    Each positive condition entails at least one listed fact (if any).
    A ban on a path precludes memory, and a ban on memory precludes a
    distinct intermediate. Richer predicates can entail necessary facts but
    cannot themselves be proved by reachability. Never infer independence
    from an empty return. In particular, we omit multi-edge reasoning.
    """
    if rule.extra_semantics:
        return ()
    others = [r for r in rules if r.key != rule.key]
    bans = [r for r in others if r.forbid]

    def prohibited(group):
        return closed(frozenset(fact for r in group for fact in r.facts))

    def contradiction(group):
        if rule.forbid:
            return rule.facts <= prohibited(group)
        blocked = prohibited([r for r in group if r.forbid] + [rule])
        return any(not r.forbid and r.facts and r.facts <= blocked for r in group)

    premises = bans if rule.forbid else others
    if not contradiction(premises):
        return ()
    # One inclusion-minimal proof. This says nothing about its uniqueness.
    for x in premises[:]:
        rest = [r for r in premises if r.key != x.key]
        if contradiction(rest):
            premises = rest
    return tuple(r.key for r in premises)
