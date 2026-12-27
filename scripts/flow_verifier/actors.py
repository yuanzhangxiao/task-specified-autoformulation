"""Bind a state once for the entire mechanism, including its signs."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

import numpy as np

from scripts.feedback_paths import audit, graph, integrate
from scripts.hypothesis_selection import evidence

from .language import CHAINS, Claim

Edge = tuple[str, str]


def verdict(status: str, basis: str, **details) -> dict:
    if status not in {"consistent", "unresolved", "conflict"}:
        raise ValueError("Invalid verdict")
    return {"status": status, "basis": basis, **details}


@dataclass(frozen=True)
class Activity:
    """Arrays correspond to the same incoming and outgoing training knots."""

    points: dict[str, np.ndarray]
    slopes: dict[Edge, np.ndarray]

    @classmethod
    def observed(cls, f: integrate.Field, mesh: integrate.Mesh, x, theta) -> Activity:
        b = mesh.batch
        previous = np.roll(x, 1, axis=1)
        reset = b.reset.astype(bool)
        previous[:, reset] = 0.0
        previous[: len(mesh.unit), reset] = b.initials
        all_x = np.hstack((previous, x))
        all_u = np.hstack((b.left, b.right))
        coords = np.vstack((f.values(all_x, theta), all_u))
        jac = f.slopes(all_x, all_u, theta)
        if not np.isfinite(jac).all() or not np.isfinite(coords).all():
            raise ValueError("Nonfinite activity")
        names = (*f.states, *f.supplied)
        slopes = {(s, t): jac[names.index(t), names.index(s)] for s, t in f.model.edges}
        return cls(dict(zip(names, coords, strict=True)), slopes)

    def at_once(
        self, edges: tuple[Edge, ...], factors: tuple[str, ...] = ()
    ) -> int | None:
        """Sufficient common context. Disjoint regimes give no positive finding."""
        masks = []
        for edge in edges:
            x = np.abs(self.slopes[edge])
            masks.append(x > max(1e-10, 1e-7 * float(x.max())))
        masks.extend(self.points[v] > 0.0 for v in factors)
        if not masks:
            raise ValueError("Missing witness")
        ix = np.flatnonzero(np.logical_and.reduce(masks))
        return int(ix[0]) if len(ix) else None


@dataclass(frozen=True)
class Realization:
    """An explicit rate realization or a limited representation of a legacy fit."""

    profile: audit.Profile
    outputs: tuple[str, ...]
    model: graph.Model | None
    gains: tuple[float, ...]
    safe: frozenset[str]
    activity: Activity | None
    endpoint: str = "rate"

    def __post_init__(self) -> None:
        if (
            not self.profile.active.keys() <= self.profile.declared
            or set(self.outputs) & set(self.profile.latent)
            or self.endpoint not in {"level", "rate"}
            or len(self.gains) != (len(self.model.flows) if self.model else 0)
            or not np.isfinite(self.gains).all()
            or (
                self.model
                and (
                    self.profile.latent != self.model.z
                    or self.model.edges != self.profile.declared
                )
            )
        ):
            raise ValueError("Realization is inconsistent with the signed graph")

    def participants(self, q: Claim) -> list[str]:
        if q.actor != "internal":
            return [q.actor]
        return sorted(
            (set(self.outputs) | set(self.profile.latent)) - {q.source, q.target}
        )

    def sample(
        self, edges: tuple[Edge, ...], factors: tuple[str, ...] = ()
    ) -> int | None:
        if self.activity is None or not set(edges) <= self.profile.active.keys():
            return None
        return self.activity.at_once(edges, factors)


def _signs(r: Realization, q: Claim, actor: str, first: str, last: str) -> str:
    if "inactive" in (first, last):
        return "unresolved"
    if q.kind == "route_via":
        return "consistent"
    # Reflecting an unoriented coordinate changes both adjacent signs. A
    # nonnegative stock or a measured participant has a supplied orientation.
    free = actor not in r.outputs and actor not in r.safe
    if q.kind == "gain_via":
        if "mixed" in (first, last):
            return "unresolved"
        if first != last:
            return "conflict"
        if free:
            return "unresolved"
        return "consistent" if first == "+" else "conflict"
    if free or last == "mixed":
        return "unresolved"
    return "consistent" if last == "-" else "conflict"


def via(r: Realization, q: Claim) -> dict:
    """Existential ordered join on one active, non-repeating route or loop."""
    if q.kind not in CHAINS:
        raise ValueError("Not an ordered path")
    if r.endpoint != "rate":
        return verdict("unresolved", "observation_map")
    p = r.profile
    options = []
    actors = set(r.participants(q))
    for row in graph.paths(p.declared, q.source, q.target):
        for i, a in enumerate(row[1:-1], 1):
            if a not in actors:
                continue
            legs = [evidence.polarity(p, row[: i + 1]), evidence.polarity(p, row[i:])]
            grade = _signs(r, q, a, *legs)
            knot = r.sample(tuple(pairwise(row)))
            if grade == "consistent" and knot is None:
                grade = "unresolved"
            options.append(
                {
                    "actor": a,
                    "path": list(row),
                    "legs": legs,
                    "knot": knot,
                    "status": grade,
                }
            )
    if not options:
        return verdict("conflict", "no_ordered_route")
    for item in options:
        if item["status"] == "consistent":
            return verdict("consistent", "same_actor", witness=item)
    grade = (
        "unresolved"
        if any(x["status"] == "unresolved" for x in options)
        else "conflict"
    )
    return verdict(
        grade,
        "activity_or_orientation" if grade == "unresolved" else "opposite_legs",
        alternatives=options,
    )


def cooperative(r: Realization, driver: str, target: str) -> dict | None:
    """Prove every driven off-diagonal walk reinforces the direct action.

    For an affine realization, propagate signs from the driver. If consistent,
    a diagonal reflection makes the driven subsystem Metzler with nonnegative
    input column. Variation of constants then excludes an opposing return,
    regardless of the diagonal dynamics and the duration of the intervention.
    """
    if r.model is None or r.endpoint != "rate":
        return None
    coefficients: dict[Edge, Fraction] = {}
    for f, g in zip(r.model.flows, r.gains, strict=True):
        if not g or not f.factors:
            continue
        if len(f.factors) != 1 or f.shape != "level":
            return None
        for e in f.effects:
            edge = f.factors[0], e[1:]
            v = Fraction(g) if e.startswith("+") else -Fraction(g)
            coefficients[edge] = coefficients.get(edge, Fraction()) + v
    if not coefficients.get((driver, target)):
        return None
    orientation = {driver: 1}
    todo = [driver]
    while todo:
        x = todo.pop()
        for (a, b), v in coefficients.items():
            if a != x or b == a or not v:
                continue
            sign = orientation[a] * (1 if v > 0 else -1)
            if b in orientation:
                if orientation[b] != sign:
                    return None
            else:
                orientation[b] = sign
                todo.append(b)
    return orientation


def opposition(r: Realization, q: Claim) -> dict:
    """Sufficient local witness using the accumulator's own feedback term.

    For a small driver shift, write b = df_t/du, c = df_a/dt_state and
    d = df_t/da. With da/dtime = c * t_state the leading return through a
    is b*c*d*h^2/2 in the target rate. Its sign relative to b is sign(c*d).
    """
    m = r.model
    if m is None or r.endpoint != "rate":
        return verdict("unresolved", "no_explicit_rate")
    s, t = q.source, q.target
    proof = cooperative(r, s, t)
    if proof:
        return verdict("conflict", "all_walks_reinforce", orientation=proof)
    evidence_rows = []
    for actor in r.participants(q):
        inputs = [
            f
            for f, g in zip(m.flows, r.gains, strict=True)
            if g != 0 and actor in {e[1:] for e in f.effects}
        ]
        pure = (
            len(inputs) == 1
            and inputs[0].shape == "level"
            and inputs[0].factors == (t,)
        )
        row = ((s, t), (t, actor), (actor, t))
        signs = [r.profile.active.get(e) for e in row]
        knot = r.sample(row)
        live = all(p in ("+", "-") for p in signs)
        hit = pure and live and signs[1] != signs[2] and knot is not None
        detail = {"actor": actor, "integrator": pure, "signs": signs, "knot": knot}
        if hit:
            return verdict("consistent", "accumulator_opposes", witness=detail)
        evidence_rows.append(detail)
    return verdict(
        "unresolved", "no_shared_integrator_witness", alternatives=evidence_rows
    )
