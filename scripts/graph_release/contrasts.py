"""Compile disjunctive graph requirements from a known experimental design.

The response at t>0 never enters contrast selection. Condition on exact starts,
shared deterministic initialization and exact, known piecewise-linear inputs.
Portions with incompatible observation grids contribute no comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isfinite

from autoformalism.research.trajectory_function_fitting import _rows

from .topology import Clause, Fact


@dataclass(frozen=True)
class Contrast:
    """Two aligned experiments and a group of post-start sample indices."""

    left: int
    right: int
    target: str
    indices: tuple[int, ...]
    clause: Clause


def _pair(a, b, left: int, right: int) -> list[Contrast]:
    if a.time != b.time:
        return []
    first = a.inputs | a.auxiliaries
    second = b.inputs | b.auxiliaries
    starts = {n for n in first if first[n][0] != second[n][0]}
    starts.update(n for n in a.targets if a.targets[n][0] != b.targets[n][0])
    static = {n for n in a.covariates if a.covariates[n] != b.covariates[n]}
    starts.update(static)
    past = {n for n in first if first[n][0] != second[n][0]}
    masks: dict[tuple, list[int]] = {}
    for i in range(1, len(a.time)):
        now = static | {n for n in first if first[n][i] != second[n][i]}
        masks.setdefault((frozenset(now), frozenset(past - now)), []).append(i)
        past.update(now)
    contrasts = []
    for y in sorted(a.targets):
        for (active, historical), indices in masks.items():
            # An ongoing difference can enter a differential or algebraic
            # equation. A past one must reach some dynamic state.
            possible = {Fact(u, y) for u in active}
            possible.update(Fact(u, y, "memory") for u in historical)
            possible.update(Fact(u, y, "initial") for u in starts)
            contrasts.append(
                Contrast(left, right, y, tuple(indices), frozenset(possible))
            )
    return contrasts


def design(rows: list[dict]) -> tuple[Contrast, ...]:
    """Use all aligned pairs, including controls with an empty clause."""
    events = _rows(rows, "train")
    return tuple(
        c
        for a, b in combinations(range(len(events)), 2)
        for c in _pair(events[a], events[b], a, b)
    )


def key(c: Clause) -> tuple:
    return len(c), tuple(sorted(c))


def irredundant(clauses) -> tuple[Clause, ...]:
    """Exact AND-of-OR reduction. A subset logically implies a superset."""
    kept: list[Clause] = []
    for candidate in sorted(set(clauses), key=key):
        if not any(c <= candidate for c in kept):
            kept.append(candidate)
    return tuple(kept)


def check_scale(rows: list[dict], scale: dict[str, float], *, positive: bool) -> None:
    if set(scale) != set(rows[0]["targets"]) or any(
        isinstance(v, bool) or not isfinite(v) or v < 0 or (positive and v == 0)
        for v in scale.values()
    ):
        raise ValueError("Provide valid per-reading scales for exactly the targets")


@dataclass(frozen=True)
class Witness:
    """Minimal reproducible counterexample to an absent transmission."""

    clause: Clause
    pair: tuple[str, str]
    target: str
    index: int
    time: float
    values: tuple[float, float]

    def report(self) -> dict:
        return {
            "any_of": sorted(self.clause),
            "pair": self.pair,
            "target": self.target,
            "index": self.index,
            "time": self.time,
            "values": self.values,
            "minimum_worst_error": abs(self.values[1] / 2 - self.values[0] / 2),
        }


def bounded(rows: list[dict], errors: dict[str, float]) -> tuple[Witness, ...]:
    """One strongest witness per distinct clause under a fixed error contract.

    Use exact differences of the serialized binary floats at the boundary.
    This is a bounded-error feasibility claim, never a noise scale estimate.
    """
    cuts = design(rows)
    check_scale(rows, errors, positive=False)
    out: dict[Clause, tuple[Fraction, Witness]] = {}
    limits = {y: 2 * Fraction(float(e)) for y, e in errors.items()}
    for c in cuts:
        a, b = rows[c.left], rows[c.right]
        x, z = a["targets"][c.target], b["targets"][c.target]
        # Round-to-nearest max may tie for two different gaps. In that
        # case compare all tied candidates exactly, including overflows.
        biggest = max(abs(float(x[i]) - float(z[i])) for i in c.indices)
        for i in c.indices:
            values = float(x[i]), float(z[i])
            if abs(values[0] - values[1]) != biggest:
                continue
            gap = abs(Fraction(values[0]) - Fraction(values[1]))
            if gap > limits[c.target] and (
                c.clause not in out or gap > out[c.clause][0]
            ):
                out[c.clause] = (
                    gap,
                    Witness(
                        c.clause,
                        (a["trajectory_id"], b["trajectory_id"]),
                        c.target,
                        i,
                        float(a["time"][i]),
                        values,
                    ),
                )
    return tuple(out[c][1] for c in sorted(out, key=key))
