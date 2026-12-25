"""Exhaust independent mechanism choices, then recheck the complete graph.

The search uses no numerical outcomes. The individual roles and available
operations are explicit assumptions. No graph edit is interpreted as a
change of answer until reachability and semantic predicates are recomputed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import prod

from scripts.graph_release.topology import Fact, Graph
from scripts.pathway_assessment.specification import Obligation

Settings = dict[str, str]


@dataclass(frozen=True)
class Axis:
    """Mutually exclusive realizations of one part of the law."""

    slot: str
    base: tuple[str, ...]
    more: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        choices = self.base + self.more
        if (
            not self.base
            or any(not isinstance(s, str) or not s for s in (self.slot, *choices))
            or len(set(choices)) != len(choices)
        ):
            raise ValueError("Need unique, nonempty options and a deletion subset")


@dataclass(frozen=True)
class Hypothesis:
    key: str
    base: bool
    choice: Settings
    graph: Graph
    facts: frozenset[Fact]
    fails: frozenset[str]


def choices(axes: Sequence[Axis], limit: int) -> Iterator[tuple[Settings, bool]]:
    """Refuse a truncated search before seeing any outcomes or making any fits."""
    names = tuple(a.slot for a in axes)
    if not names or len(set(names)) != len(names):
        raise ValueError("Need distinct slots")
    domains = tuple(a.base + a.more for a in axes)
    n = prod(map(len, domains))
    if n > limit:
        raise ValueError(f"Need {n} realizations, above capacity {limit}")
    for row in product(*domains):
        yield (
            dict(zip(names, row, strict=True)),
            all(z in a.base for a, z in zip(axes, row, strict=True)),
        )


def failures(
    requirements: Sequence[Obligation],
    facts: frozenset[Fact],
    meanings: Mapping[str, bool],
) -> frozenset[str]:
    """A richer predicate always needs an explicit constructive interpretation."""
    needed = {r.key for r in requirements if r.extra_semantics}
    if set(meanings) != needed or any(type(t) is not bool for t in meanings.values()):
        raise ValueError("Unassessed semantic requirement or undeclared meaning")
    result = set()
    for rule in requirements:
        reaches = bool(rule.facts & facts)
        passes = not reaches if rule.forbid else reaches or not rule.facts
        if not passes or not meanings.get(rule.key, True):
            result.add(rule.key)
    return frozenset(result)


Build = Callable[[Settings], tuple[Graph, Mapping[str, bool]]]


def generate(
    axes: Sequence[Axis],
    requirements: Sequence[Obligation],
    build: Build,
    *,
    limit: int = 4096,
) -> tuple[Hypothesis, ...]:
    """Enumerate both signs of each query without assuming other clauses true."""
    if not requirements or len({r.key for r in requirements}) != len(requirements):
        raise ValueError("Need unique requirements")
    endpoints = frozenset(f.target for r in requirements for f in r.facts)
    bank = []
    for i, (point, base) in enumerate(choices(axes, limit)):
        graph, meanings = build(dict(point))
        facts = graph.support(endpoints)
        failed = failures(requirements, facts, meanings)
        bank.append(Hypothesis(f"h{i:04}", base, point, graph, facts, failed))
    return tuple(bank)


def comparisons(
    bank: Sequence[Hypothesis], requirements: Sequence[Obligation]
) -> dict[str, dict]:
    """Find all minimum-collateral failure patterns relative to full compliance.

    A minimum of zero means the claim can be changed independently. It does
    not imply the two equations differ by a single term. The whole comparison
    includes every challenger. Indices are in the supplied bank.
    """
    keys = {r.key for r in requirements}
    if not keys or len(keys) != len(requirements) or "entire" in keys:
        raise ValueError("Invalid requirement keys")
    if not bank or any(not b.fails <= keys for b in bank):
        raise ValueError("Empty bank or foreign failure")
    good = [i for i, b in enumerate(bank) if not b.fails]
    result = {}
    for key in [r.key for r in requirements] + ["entire"]:
        hits = [
            i
            for i, b in enumerate(bank)
            if (bool(b.fails) if key == "entire" else key in b.fails)
        ]
        cost = None
        patterns = []
        if hits and key != "entire":
            cost = min(len(bank[i].fails) - 1 for i in hits)
            hits = [i for i in hits if len(bank[i].fails) == cost + 1]
            patterns = sorted({tuple(sorted(bank[i].fails - {key})) for i in hits})
        status = (
            "no_compliant_candidate"
            if not good
            else "no_rival"
            if not hits
            else "whole"
            if key == "entire"
            else "coupled"
            if cost
            else "isolated"
        )
        result[key] = {
            "status": status,
            "collateral": cost,
            "companions": patterns,
            "compliant": good,
            "rivals": hits,
        }
    return result
