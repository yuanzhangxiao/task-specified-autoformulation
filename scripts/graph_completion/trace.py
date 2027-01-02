"""Sufficient equality certificates over the actual interpolated histories.

A proof here is about a fixed support with arbitrary admissible parameters.
It is never a reason to remove an ancestor from the construction queue.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from math import fsum, isfinite

from scripts.information_revision.evidence import Evidence, Pair, _common
from scripts.information_revision.masked import ZERO_AT_ORIGIN, floor
from scripts.robust_transfer import models


@dataclass(frozen=True)
class Term:
    arguments: frozenset[str]
    masks: frozenset[str]
    equations: frozenset[str]


def compile_terms(ev: Evidence, model: dict, addition: dict | None) -> tuple[Term, ...]:
    """Only transforms known to vanish at zero can disable their first factor."""
    g = models.restore(ev.t.brief, model)
    terms = []
    for f in g.flows:
        start = 0 if f.shape in ZERO_AT_ORIGIN else 1
        terms.append(
            Term(
                frozenset(f.factors),
                frozenset(f.factors[start:]),
                frozenset(e[1:] for e in f.effects),
            )
        )
    if addition:
        # An approved scalar expression may vary with any of its arguments.
        terms.append(
            Term(
                frozenset(q["name"] for q in addition["axes"]),
                frozenset(),
                frozenset([addition["target"]]),
            )
        )
    states = set(ev.t.brief.y) | set(g.z)
    for term in terms:
        if term.arguments - states - set(ev.t.brief.u) or term.equations - states:
            raise ValueError("Unbound role")
    return tuple(terms)


def propagate(
    terms: tuple[Term, ...], old: set[str], changed: set[str], zero: set[str]
) -> set[str]:
    """Conservatively close within an interval. Old differences never disappear."""
    possible = set(old)
    while True:
        before = len(possible)
        for term in terms:
            if term.masks.isdisjoint(zero) and not term.arguments.isdisjoint(
                possible | changed
            ):
                possible.update(term.equations)
        if before == len(possible):
            return possible


def _merge(groups, a, b):
    if a not in groups:
        groups[a] = {a}
    if b not in groups[a]:
        joint = groups[a].union(groups.get(b, {b}))
        for i in joint:
            groups[i] = joint


@dataclass(frozen=True)
class Gap:
    a: int
    b: int
    target: str
    sources: tuple[str, ...]
    indices: tuple[int, ...]
    zero_factors: tuple[str, ...]
    masked_processes: tuple[int, ...]
    gap_sd: float

    def pair(self) -> Pair:
        return Pair(
            self.a,
            self.b,
            self.target,
            self.sources,
            self.indices[0],
            self.indices[-1] + 1,
            self.gap_sd,
        )


@dataclass(frozen=True)
class Diagnosis:
    gaps: tuple[Gap, ...]
    bounds: dict

    @property
    def total(self) -> float:
        return fsum(v["floor"] for v in self.bounds.values())

    def record(self) -> dict:
        return {
            "gaps": [asdict(g) for g in self.gaps],
            "floor": self.total,
            "bounds": self.bounds,
        }

    def locations(self) -> set:
        return {(g.a, g.b, g.target, k) for g in self.gaps for k in g.indices}


def diagnose(ev: Evidence, model: dict, addition: dict | None = None) -> Diagnosis:
    """Use only clean matched starts, covariates and the maximal common grid prefix."""
    if ev.t.noisy or ev.errors:
        raise ValueError("Conditional completion requires clean observations")
    terms = compile_terms(ev, model, addition)
    b, rows = ev.t.brief, ev.t.rows
    signals = [r["inputs"] | r["auxiliaries"] for r in rows]
    equal = {y: defaultdict(dict) for y in b.y}
    gaps = []
    for i, j in combinations(range(len(rows)), 2):
        n = _common(rows[i], rows[j])
        if n < 2:
            continue
        ever, previous, masked, zeros = set(), set(), set(), set()
        hits = defaultdict(list)
        blocked = {}
        for k in range(1, n):
            changed, zero = set(), set()
            for u in ev.roles:
                x, v = (tuple(signals[r][b.keys[u]][k - 1 : k + 1]) for r in (i, j))
                if x != v:
                    changed.add(u)
                elif x[0] == x[1] == 0:
                    zero.add(u)
            ever.update(changed)
            previous = propagate(terms, previous, changed, zero)
            if ever:
                for index, f in enumerate(terms):
                    if f.arguments.isdisjoint(previous | changed):
                        continue
                    if kills := zero & f.masks:
                        masked.add(index)
                        zeros.update(kills)
            if set(b.y) <= previous:
                break
            for y in b.y:
                if y in previous:
                    continue
                _merge(equal[y][k], i, j)
                name = b.keys[y]
                d = abs(rows[i]["targets"][name][k] - rows[j]["targets"][name][k])
                if d > 2 * ev.radius[y]:
                    key = (y, tuple(sorted(ever)))
                    hits[key].append((k, d / ev.scales[y]))
                    blocked[key] = tuple(sorted(zeros)), tuple(sorted(masked))
        for (y, sources), items in hits.items():
            zero_factors, lost = blocked[y, sources]
            gaps.append(
                Gap(
                    i,
                    j,
                    y,
                    sources,
                    tuple(k for k, _ in items),
                    zero_factors,
                    lost,
                    max(d for _, d in items),
                )
            )
    bounds = {
        y: floor(rows, b.keys[y], ev.scales[y], len(b.y), parts)
        for y, parts in equal.items()
    }
    result = Diagnosis(tuple(gaps), bounds)
    if not isfinite(result.total):
        raise ArithmeticError("Nonfinite equality projection")
    return result


def eligibility(ev: Evidence, point: dict | None) -> tuple[str, Diagnosis | None]:
    """Separate non-ODEs, unknown noise and inconsistent input contracts."""
    if ev.t.noisy or ev.errors:
        return "uncertain_data", None
    if ev.impossible:
        return "inconsistent_inputs", None
    if not point or "model" not in point:
        return "outside_ode_scope", None
    finding = diagnose(ev, point["model"], point.get("addition"))
    if finding.total > point["result"]["loss"] + 1e-8 * max(
        1.0, point["result"]["loss"]
    ):
        raise ArithmeticError("Diagnostic exceeds training loss")
    if not finding.gaps:
        return "no_obstruction", finding
    if point.get("addition"):
        return "preserve_composite", finding
    return "complete", finding
