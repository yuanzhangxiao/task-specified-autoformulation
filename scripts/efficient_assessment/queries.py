"""Certificate search for several overlapping questions about the same bank."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import inf, isfinite

import numpy as np

from scripts.competing_hypotheses.generation import comparisons
from scripts.competing_hypotheses.grammar import Program
from scripts.competing_hypotheses.numerics import Fold
from scripts.competing_hypotheses.selection import TIE, Fit, best

from .shared import Job, Work


@dataclass(frozen=True)
class Queries:
    """Each group is a set of graphs with an optional training sign filter."""

    labels: dict[str, int]
    groups: tuple[tuple[tuple[int, ...], bool], ...]
    belongs: tuple[tuple[int, ...], ...]

    @classmethod
    def compile(cls, program: Program) -> Queries:
        """Deduplicate identical comparisons without merging result labels."""
        labels = {}
        known = {}
        bank = program.bank

        def add(name, ids, clean):
            if name in labels:
                raise ValueError("Duplicate comparison label")
            key = tuple(ids), clean
            labels[name] = known.setdefault(key, len(known))

        for name, base in (("deletion", True), ("expanded", False)):
            subset = [i for i, h in enumerate(bank) if not base or h.base]
            choices = comparisons([bank[i] for i in subset], program.requirements)
            for clean in (False, True):
                arm = name + ("_domain" if clean else "")
                add(
                    arm + "/parent",
                    [subset[i] for i in choices["entire"]["compliant"]],
                    clean,
                )
                for k, opt in choices.items():
                    add(
                        arm + "/opponent/" + k,
                        [subset[i] for i in opt["rivals"]],
                        clean,
                    )
        patterns = defaultdict(list)
        for i, h in enumerate(bank):
            patterns[tuple(sorted(h.fails))].append(i)
        for pat, ids in sorted(patterns.items()):
            add("pattern/" + repr(pat), ids, False)
        members = [[] for _ in bank]
        for (ids, _), group in known.items():
            for i in ids:
                members[i].append(group)
        if not all(members):
            raise ValueError("Uncovered structure")
        return cls(labels, tuple(known), tuple(map(tuple, members)))


@dataclass
class Frontier:
    """Retain all numerical ties until the last improvement has been seen."""

    clean: bool
    minimum: float = inf
    ties: list[Fit] = field(default_factory=list)

    def beaten(self, floor: float) -> bool:
        return floor > self.minimum + TIE * max(1.0, self.minimum)

    def visit(self, a: Fit) -> None:
        if (self.clean and a.warnings) or self.beaten(a.error):
            return
        if a.error < self.minimum:
            self.minimum = a.error
            self.ties = [b for b in self.ties if not self.beaten(b.error)]
        self.ties.append(a)


@dataclass
class Search:
    answers: dict[str, Fit | None]
    visits: list[tuple[int, int, float, bool]]
    skipped: list[Job]
    positive: int
    ranked: list[int]


def search(
    q: Queries, program: Program, f: Fold, work: Work, order: str, seed: tuple[int, ...]
) -> Search:
    """Skip a job only when all affected comparisons have strictly better fits."""
    if program.task != f.task or len(q.belongs) != len(program.bank):
        raise ValueError("Inconsistent task")
    jobs = work.jobs.copy()
    if order == "priority":
        jobs.sort(key=lambda j: (j.floor, j.graph, j.index))
    elif order == "random":
        np.random.default_rng(seed).shuffle(jobs)
    elif order != "full":
        raise ValueError("Unknown search order")
    groups = [Frontier(clean) for _, clean in q.groups]
    checks = [tuple(groups[t] for t in ids) for ids in q.belongs]
    visits = []
    skipped = []
    rank = {}
    for job in jobs:
        if not isfinite(job.floor) or job.floor < 0 or job.index < -1:
            raise ValueError("Invalid job")
        affected = checks[job.graph]
        if order != "full" and all(x.beaten(job.floor) for x in affected):
            skipped.append(job)
            continue
        h = program.bank[job.graph]
        g = h.graph
        cost = (len(g.states), len(g.edges) + len(g.initial))
        count = 0
        for i, p in enumerate(work.predict(job), start=max(0, job.index)):
            p.check(f)
            value = p.fit_score(f)
            if not isfinite(value) or value < job.floor:
                raise ArithmeticError("Invalid or nonconservative fit screen")
            a = Fit(h.key, i, value, (*cost, len(p.coefficients)), p.warnings(f, f.fit))
            visits.append((job.graph, i, value, bool(a.warnings)))
            rank[a.tag] = len(visits)
            for x in affected:
                x.visit(a)
            count += 1
        if not count or (job.index >= 0 and count != 1):
            raise ValueError("Operator gave an unexpected number of settings")
    winners = [best(s.ties) for s in groups]
    return Search(
        {name: winners[j] for name, j in q.labels.items()},
        visits,
        skipped,
        sum(j.floor > 0 for j in jobs),
        [rank[a.tag] for a in winners if a is not None],
    )
