"""Find the closest rival without looking at unobserved outcomes.

A rival is evaluated at the rate winning on the fitting events. Its
distance lower bound is a different optimization over the omitted schedules.
In particular, never choose a rate by how well it mimics the reference.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from autoformalism.research import formal_task as ft
from scripts.competing_hypotheses import proximity, selection
from scripts.competing_hypotheses.generation import Hypothesis
from scripts.competing_hypotheses.grammar import Program
from scripts.competing_hypotheses.numerics import Fold, Prediction

from . import shared
from .queries import Frontier

ORDERS = ("full", "training", "random", "priority")


@dataclass
class Outcome:
    design: proximity.Design
    reference: Prediction
    counts: dict[str, int]
    # Minimum across rates. These values are only used to exclude whole graphs.
    floors: dict[int, float]


def distance_floor(
    program: Program, f: Fold, reference: Prediction
) -> tuple[dict[int, float], shared.Work]:
    """Relax readouts on *predicted* target paths, keep the fitted upstream law."""
    reference.check(f)
    hold = ~f.fit
    if not hold.any() or program.task != f.task:
        raise ValueError("A split with matching roles is required")
    observed = {s: reference.values[s][hold, 1:] for s in f.starts}
    objective = replace(f, fit=hold, observed=observed)
    typed = [m for m in f.task.mechanisms if not isinstance(m, ft.Path)]
    if (
        len(typed) == 1
        and isinstance(typed[0], ft.Removal)
        and not f.extra
        and f.project is None
    ):
        work = shared._removal(program, f, typed[0], objective=objective)
    else:
        work = shared.prepare(program, objective, screen=True)
    n = sum(x.size for x in observed.values())
    floors = {}
    for j in work.jobs:
        score = float(np.sqrt(j.floor * n))
        floors[j.graph] = min(floors.get(j.graph, score), score)
    if len(floors) != len(program.bank):
        raise ValueError("Incomplete distance relaxation")
    return floors, work


def matched(h0: Hypothesis, h: Hypothesis) -> bool:
    """The matched-rate comparison in the original regulated response menu."""
    option = h.choice.get("slow")
    return (
        h0.choice.get("slow") == "serial"
        and option in {"parallel", "supply"}
        and h.choice == h0.choice | {"slow": option}
    )


class Visit:
    """Materialize rate trials once, retaining current ties and a matched point."""

    def __init__(self, program: Program, f: Fold, *, train: bool):
        self.f = f
        self.program = program
        self.work = shared.prepare(program, f, screen=train)
        self.by_graph = defaultdict(list)
        for j in self.work.jobs:
            self.by_graph[j.graph].append(j)
        self.trials = 0

    def choose(
        self, graphs: list[int], *, force: int | None = None
    ) -> list[tuple[Hypothesis, selection.Fit, Prediction]]:
        """Select a training winner, retaining a forced index on a single graph."""
        if force is not None and len(graphs) != 1:
            raise ValueError("A matched setting must identify a graph")
        jobs = [t for g in graphs for t in self.by_graph[g]]
        jobs.sort(key=lambda t: (t.floor, t.graph, t.index))
        frontier = Frontier(clean=False)
        points = {}
        extra = None
        for job in jobs:
            if frontier.beaten(job.floor) and (
                force is None or job.index not in (-1, force)
            ):
                continue
            h = self.program.bank[job.graph]
            g = h.graph
            for j, p in enumerate(self.work.predict(job), start=max(0, job.index)):
                p.check(self.f)
                self.trials += 1
                loss = p.fit_score(self.f)
                if not isfinite(loss) or loss < job.floor:
                    raise ArithmeticError("Invalid fit or nonconservative lower bound")
                if frontier.beaten(loss) and j != force:
                    continue
                cost = (
                    len(g.states),
                    len(g.edges) + len(g.initial),
                    len(p.coefficients),
                )
                fit = selection.Fit(
                    h.key, j, loss, cost, p.warnings(self.f, self.f.fit)
                )
                point = (h, fit, p)
                if j == force:
                    extra = point
                frontier.visit(fit)
                points[fit.tag] = point
                points = {a.tag: points[a.tag] for a in frontier.ties}
        best = selection.best(frontier.ties)
        if best is None or (force is not None and extra is None):
            raise ValueError("Missing requested comparison")
        result = [points[best.tag]]
        if extra is not None and best.index != force:
            result.append(extra)
        return result


def build(program: Program, f: Fold, order: str, seed: tuple[int, ...]) -> Outcome:
    """Preserve the original menu order independently of the visiting sequence."""
    if order not in ORDERS:
        raise ValueError("Unknown policy")
    visit = Visit(program, f, train=order != "full")
    bank = program.bank
    parent = [i for i, h in enumerate(bank) if h.base and not h.fails]
    h0, winner, base = visit.choose(parent)[0]
    root = proximity.make_point(h0, winner, base, f, base)
    rivals = [i for i, h in enumerate(bank) if h.fails]
    groups = dict.fromkeys((bank[i].fails, bank[i].base) for i in rivals)
    cost = {
        "parent_trials": visit.trials,
        "parents": len(parent),
        "rivals": len(rivals),
        "fit_shared": visit.work.shared_solves,
        "fit_upstream": visit.work.upstream,
        "distance_shared": 0,
        "distance_upstream": 0,
        "skipped": 0,
    }
    if order in ("priority", "random"):
        floors, w = distance_floor(program, f, base)
        cost.update(distance_shared=w.shared_solves, distance_upstream=w.upstream)
        if order == "random":
            np.random.default_rng(seed).shuffle(rivals)
        else:
            rivals.sort(key=lambda i: (floors[i], i))
    else:
        floors = dict.fromkeys(rivals, 0.0)
    best = {}
    for i in rivals:
        h = bank[i]
        key = h.fails, h.base
        if key in best and floors[i] > best[key][0][0]:
            cost["skipped"] += 1
            continue
        force = winner.index if matched(h0, h) else None
        for _, a, p in visit.choose([i], force=force):
            point = proximity.make_point(h, a, p, f, base)
            distance = float(np.linalg.norm(point.mean))
            if not isfinite(distance) or distance < floors[i]:
                raise ArithmeticError("Unsound forecast distance bound")
            rank = distance, point.name
            if key not in best or rank < best[key][0]:
                best[key] = (rank, point)
    cost["trials"] = visit.trials
    design = proximity.Design(
        tuple(x.key for x in program.requirements),
        (root, *(best[key][1] for key in groups)),
    ).retain()
    return Outcome(design, base, cost, floors)
