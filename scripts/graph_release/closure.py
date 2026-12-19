"""Closed tests of graph absences and lazy, simultaneous repair clauses.

The true set of absences is one member of the lattice. Every uncovered
intersection is treated as compatible, including when the budget runs out.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import causal_assess, projection
from .topology import Clause, Fact


@dataclass(frozen=True)
class Local:
    """The log conditional ratio is profile minus nuisance."""

    profile: float
    nuisance: float

    def __post_init__(self):
        if (
            not np.isfinite([self.profile, self.nuisance]).all()
            or self.nuisance > 1e-10
        ):
            raise ArithmeticError("Unresolved intersection")

    def exceeds(self, other: Local, threshold: float) -> bool:
        margin = 1e-10 * (1.0 + abs(self.profile) + abs(other.nuisance) + threshold)
        return self.profile - other.nuisance > threshold + margin


@dataclass(frozen=True)
class Constraints:
    """The maximal masks still permitted encode all necessary disjunctions."""

    atoms: tuple[Fact, ...]
    allowed: tuple[int, ...]
    evaluated: int
    certified_intervals: int
    unresolved: int

    @property
    def clauses(self) -> tuple[Clause, ...]:
        """Expose the target set to the graph solver without enumerating cuts."""
        return (frozenset(self.atoms),)

    def individual(self) -> tuple[Clause, ...]:
        """All individually required transmissions can be read off immediately."""
        if not self.allowed:
            return (frozenset(),)
        union = 0
        for b in self.allowed:
            union |= b
        return tuple(
            frozenset({f}) for i, f in enumerate(self.atoms) if not (union >> i) & 1
        )

    def consistent(self, absent: int) -> bool:
        if not 0 <= absent < 1 << len(self.atoms):
            raise ValueError("Mask outside design")
        return any(absent & b == absent for b in self.allowed)

    def obstruction(self, support: frozenset[Fact]) -> Clause | None:
        """Shrink an excluded graph's missing set to one minimal clause."""
        mask = sum(1 << i for i, f in enumerate(self.atoms) if f not in support)
        if self.consistent(mask):
            return None
        for i in reversed(range(len(self.atoms))):
            if mask & (1 << i) and not self.consistent(mask ^ (1 << i)):
                mask ^= 1 << i
        return decode(self.atoms, mask)

    def minimum_needed(self, subset: Clause) -> int | None:
        """Simultaneous lower confidence bound on the number of present facts."""
        if not self.allowed:
            return None
        requested = sum(1 << i for i, f in enumerate(self.atoms) if f in subset)
        return min((requested & ~b).bit_count() for b in self.allowed)


def decode(atoms: tuple[Fact, ...], mask: int) -> Clause:
    return frozenset(f for i, f in enumerate(atoms) if mask >> i & 1)


def solve(
    atoms: tuple[Fact, ...],
    local: Callable[[int], Local],
    *,
    alpha: float = 0.025,
    budget: int = 2048,
) -> Constraints:
    """Exact closed testing if completed, conservative if interrupted.

    For L subset S subset U, profile(L)-nuisance(U) lower-bounds
    log E(S). Both components are nondecreasing with additional absences.
    """
    critical = projection.threshold(alpha)
    if type(budget) is not int or budget < 0 or len(set(atoms)) != len(atoms):
        raise ValueError("Need a distinct family and nonnegative work budget")
    cache: dict[int, Local] = {}
    possible: set[int] = set()
    certified = unknown = 0

    def keep(hi: int) -> None:
        nonlocal possible
        if not any(hi & b == hi for b in possible):
            possible = {b for b in possible if b & hi != b}
            possible.add(hi)

    def value(k: int) -> Local | None:
        if k not in cache and len(cache) < budget:
            cache[k] = local(k)
        return cache.get(k)

    todo = [(0, (1 << len(atoms)) - 1)]
    while todo:
        lo, hi = todo.pop()
        if any(hi & b == hi for b in possible):
            continue
        upper = value(hi)
        if upper is None or not upper.exceeds(upper, critical):
            unknown += int(upper is None)
            keep(hi)
            continue
        if lo == hi:
            certified += 1
            continue
        lower = value(lo)
        if lower is not None and lower.exceeds(upper, critical):
            certified += 1
            continue
        if lower is None:
            # The unvisited proper subsets remain possible. Cover them by
            # their maximal members, preserving the certificate for hi.
            undetermined = hi ^ lo
            while undetermined:
                bit = undetermined & -undetermined
                keep(hi ^ bit)
                undetermined ^= bit
            unknown += 1
            continue
        free = hi ^ lo
        bit = free & -free
        todo.extend(((lo, hi ^ bit), (lo | bit, hi)))
    return Constraints(atoms, tuple(sorted(possible)), len(cache), certified, unknown)


def inventory(envelope: causal_assess.EqualityEnvelope) -> tuple[Fact, ...]:
    """Only facts that can change some equality need a lattice coordinate."""
    return tuple(sorted(set().union(*(group[0] for group in envelope.groups))))


def test_graphs(
    envelope: causal_assess.EqualityEnvelope,
    law: projection.Mixture,
    data: np.ndarray,
    *,
    alpha: float = 0.025,
    budget: int = 2048,
    conditional: bool = True,
) -> Constraints:
    """Risk applies to a fixed cohort of observations. No optional looks."""
    atoms = inventory(envelope)
    if np.shape(data) != (envelope.n,):
        raise ValueError("Expected one independent cohort of observations")
    ll = law.density(data)

    def local(mask: int):
        group = projection.partition(envelope, decode(atoms, mask))
        s = projection.score(law, group, data, logs=ll)
        return Local(float(s.profile[0]), float(s.nuisance[0]) if conditional else 0.0)

    return solve(atoms, local, alpha=alpha, budget=budget)
