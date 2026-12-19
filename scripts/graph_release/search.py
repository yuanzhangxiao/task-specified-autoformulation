"""Exact bounded graph construction and repair by branching on necessary edits.

A search node fixes a partial set of edits. Remaining edits are optional.
No assumption is made that one edge can satisfy a whole path on its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count

from .contrasts import irredundant
from .evidence import Screen
from .topology import Clause, Fact, Graph


@dataclass(frozen=True)
class Edit:
    """Add one or more dependencies. Each shared resource costs one extra unit."""

    name: str
    graph: Graph
    cost: int = 1
    resources: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Problem:
    """Monotone path requirements, forbidden transmissions and an optional test."""

    base: Graph
    edits: tuple[Edit, ...]
    required: tuple[Clause, ...] = ()
    forbidden: frozenset[Fact] = frozenset()
    evidence: Screen | None = None

    def __post_init__(self):
        if len({e.name for e in self.edits}) != len(self.edits) or any(
            not e.name or type(e.cost) is not int or e.cost < 1 for e in self.edits
        ):
            raise ValueError("Edits need distinct names and positive integral costs")
        if any(
            f.kind not in {"path", "initial", "memory", "delayed_path"}
            for f in self.requests
        ):
            raise ValueError("Unexpected path kind")

    @property
    def requests(self) -> frozenset[Fact]:
        cuts = self.evidence.clauses if self.evidence is not None else ()
        return self.forbidden.union(*self.required, *cuts)

    def graph(self, picked: tuple[int, ...]) -> Graph:
        out = self.base
        for i in picked:
            out = out | self.edits[i].graph
        return out

    def cost(self, picked: tuple[int, ...]) -> int:
        resources = set()
        total = 0
        for i in picked:
            total += self.edits[i].cost
            resources.update(self.edits[i].resources)
        return total + len(resources)

    def eligible(self, graph: Graph) -> bool:
        support = graph.support(frozenset(f.target for f in self.requests))
        return (
            not support & self.forbidden
            and all(c & support for c in self.required)
            and (self.evidence is None or self.evidence.obstruction(support) is None)
        )


@dataclass(frozen=True, order=True)
class Solution:
    cost: int
    picked: tuple[int, ...]


@dataclass(frozen=True)
class Certificate:
    """Lower bound for branches still in the queue, after cost pruning."""

    solutions: tuple[Solution, ...]
    frontier: int | None
    status: str
    work: dict[str, int]

    @property
    def exact(self) -> bool:
        """Includes a cost certificate, not a guarantee of numerical fit."""
        return self.status in {"certified", "exhausted"}


def _closure(edges, seeds: set[str]) -> set[str]:
    out = set(seeds)
    adjacent: dict[str, set[str]] = {}
    for u, v in edges:
        adjacent.setdefault(u, set()).add(v)
    todo = list(seeds)
    while todo:
        for v in adjacent.get(todo.pop(), ()):
            if v not in out:
                out.add(v)
                todo.append(v)
    return out


def _frontier(
    f: Fact,
    base: Graph,
    optimistic: Graph,
    pending: tuple[int, ...],
    edits: tuple[Edit, ...],
) -> set[int]:
    """The last missing edge or dynamic vertex must enter a settled suffix."""
    suffix = _closure(((v, u) for u, v in base.edges), {f.target})
    starts = (
        {x for u, x in optimistic.initial if u == f.source}
        if f.kind == "initial"
        else {f.source}
    )
    prefix = _closure(optimistic.edges, starts)
    slots = set()
    for i in pending:
        g = edits[i].graph
        if (
            any(u in prefix and v in suffix for u, v in g.edges - base.edges)
            or (
                f.kind == "initial"
                and any(
                    u == f.source and v in suffix for u, v in g.initial - base.initial
                )
            )
            or (
                f.kind in {"memory", "delayed_path", "initial"}
                and (g.states - base.states) & prefix & suffix
            )
        ):
            slots.add(i)
    return slots


def _pack(groups: tuple[tuple[int, ...], ...], edits: tuple[Edit, ...]) -> int:
    """Cost relaxation via disjoint unhit sets. Shared overhead never doubled."""
    seen: set[int] = set()
    total = 0
    for g in groups:
        if seen.isdisjoint(g):
            total += min(edits[i].cost for i in g)
            seen.update(g)
    return total


def search(
    problem: Problem,
    *,
    keep: int = 1,
    nodes: int = 10_000,
    budget: int | None = None,
    packing: bool = True,
    can_complete: Callable[[tuple[int, ...], tuple[int, ...]], bool] | None = None,
    accept: Callable[[tuple[int, ...]], bool] | None = None,
) -> Certificate:
    """Return k cheapest supports, or an explicit bound after a node limit.

    can_complete must be an admissible relaxation, true whenever any subset of
    pending edits could qualify. accept checks a concrete support only. Extras
    above a structurally minimal solution are part of the search space.
    """
    if (
        type(keep) is not int
        or type(nodes) is not int
        or min(keep, nodes) < 1
        or (budget is not None and (type(budget) is not int or budget < 0))
    ):
        raise ValueError("Invalid search limits")
    work = {
        "expanded": 0,
        "generated": 0,
        "forbidden": 0,
        "unreachable": 0,
        "cost": 0,
        "bound": 0,
        "tested": 0,
        "feasible": 0,
        "queued_peak": 0,
    }
    targets = frozenset(f.target for f in problem.requests)
    e = problem.evidence
    cuts = irredundant(problem.required + (e.individual() if e is not None else ()))
    edits = problem.edits
    todo = []
    seq = count()
    best: list[Solution] = []

    @lru_cache(maxsize=4096)
    def closure(g: Graph):
        return g.support(targets)

    def expensive(cost: int) -> bool:
        return (budget is not None and cost > budget) or (
            len(best) >= keep and cost > best[-1].cost
        )

    def queue(picked: tuple[int, ...], pending: tuple[int, ...], lower: int):
        cost = problem.cost(picked)
        if expensive(max(cost, lower)):
            work["cost"] += 1
            return
        work["generated"] += 1
        heappush(todo, (max(cost, lower), -cost, next(seq), picked, pending))
        work["queued_peak"] = max(work["queued_peak"], len(todo))

    queue((), tuple(range(len(edits))), 0)
    while todo and work["expanded"] < nodes:
        if len(best) == keep and todo[0][0] > best[-1].cost:
            break
        lower, _, _, picked, pending = heappop(todo)
        work["expanded"] += 1
        g = problem.graph(picked)
        facts = closure(g)
        if facts & problem.forbidden:
            work["forbidden"] += 1
            continue
        if can_complete is not None and not can_complete(picked, pending):
            work["bound"] += 1
            continue
        outstanding = [c for c in cuts if not c & facts]
        if e is not None and not outstanding:
            extra = e.obstruction(facts)
            if extra is not None:
                outstanding.append(extra)
        cost = problem.cost(picked)
        if outstanding:
            union = g | problem.graph(pending)
            possible = closure(union)
            if any(not c & possible for c in outstanding) or (
                e is not None and e.obstruction(possible) is not None
            ):
                work["unreachable"] += 1
                continue
            groups = set()
            slots_by_fact = {}
            for clause in outstanding:
                slots = set()
                for f in clause & possible:
                    if f not in slots_by_fact:
                        slots_by_fact[f] = _frontier(f, g, union, pending, edits)
                    slots.update(slots_by_fact[f])
                if not slots:
                    raise AssertionError("Optimistic path has no admissible frontier")
                groups.add(tuple(sorted(slots)))
            ordered = tuple(sorted(groups, key=lambda s: (len(s), s)))
            charge = _pack(ordered, edits) if packing else 0
            lower = max(lower, cost + charge)
            if expensive(lower):
                work["cost"] += 1
                continue
            branch = ordered[0]
        else:
            work["tested"] += 1
            if accept is None or accept(picked):
                best = sorted([*best, Solution(cost, picked)])[:keep]
                work["feasible"] += 1
            branch = pending
        # Partition all nonempty valid extensions by the first chosen edit
        # in this branch. Other edits can still be chosen in the children.
        if not branch or expensive(cost + 1):
            continue
        skipped = set()
        for i in branch:
            skipped.add(i)
            queue(
                tuple(sorted((*picked, i))),
                tuple(k for k in pending if k not in skipped),
                lower,
            )

    frontier = todo[0][0] if todo else None
    # If k were found, equality certifies cost but leaves tied order unsettled.
    if len(best) == keep and (frontier is None or frontier > best[-1].cost):
        status = "certified"
    elif frontier is None:
        status = "exhausted"
    else:
        status = "incomplete"
    return Certificate(tuple(best), frontier, status, work)
