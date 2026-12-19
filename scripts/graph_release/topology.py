"""Graph signatures of causal ODEs with explicit algebraic readouts.

An edge is (source, destination). Initial observations have their own edges:
they may affect a state at the start but cannot carry later interventions.
Reachability is an upper bound, even in the presence of zero coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import TopologicalSorter
from typing import Literal, NamedTuple

from autoformalism.research.trajectory_function_fitting import validate_formula

Edge = tuple[str, str]
Kind = Literal["path", "memory", "delayed_path", "initial"]


class Fact(NamedTuple):
    """A possible transmission. Memory may be the endpoint itself."""

    source: str
    target: str
    kind: Kind = "path"


Clause = frozenset[Fact]


@dataclass(frozen=True)
class Graph:
    """Set union is valid inside a search with fixed variable types."""

    states: frozenset[str] = frozenset()
    edges: frozenset[Edge] = frozenset()
    initial: frozenset[Edge] = frozenset()

    def __or__(self, other: Graph) -> Graph:
        return Graph(
            self.states | other.states,
            self.edges | other.edges,
            self.initial | other.initial,
        )

    @classmethod
    def from_spec(cls, spec: dict) -> Graph:
        """Require matching equation symbols and causal, deployable starts."""
        g = spec["graph"]
        validate_formula(g, spec["formula"])
        types = g["variable_types"]
        rules = g["initializers"]
        if set(types) != set(g["sources"]) or set(types.values()) - {
            "algebraic",
            "differential",
        }:
            raise ValueError("Invalid variable types or sources")
        algebra = set(types) - set(rules)
        TopologicalSorter(
            {n: set(g["sources"][n]) & algebra for n in algebra}
        ).prepare()
        linked = {s: set(r.get("state_initials", ())) for s, r in rules.items()}
        starts: dict[str, set[str]] = {}
        for s in TopologicalSorter(linked).static_order():
            if s not in rules:
                raise ValueError("Initializer references an unknown state")
            rule = rules[s]
            if (
                rule["mode"] not in {"observed_initial", "map", "value"}
                or rule.get("scope", "shared_training") != "shared_training"
            ):
                raise ValueError("Require shared causal initializations")
            starts[s] = set(rule.get("public_initials", ()))
            if rule["mode"] == "observed_initial":
                starts[s].add(rule["channel"])
            for predecessor in linked[s]:
                starts[s].update(starts[predecessor])
        return cls(
            frozenset(rules),
            frozenset((u, y) for y, cols in g["sources"].items() for u in cols),
            frozenset((u, y) for y, cols in starts.items() for u in cols),
        )

    def support(self, targets: frozenset[str]) -> frozenset[Fact]:
        """Reverse transitive closure including dynamic excursions on cycles."""
        rhs: dict[str, set[str]] = {}
        for u, y in self.edges:
            rhs.setdefault(y, set()).add(u)
        sources: dict[str, set[str]] = {}
        for u, y in self.initial:
            sources.setdefault(y, set()).add(u)

        def ancestors(y: str) -> set[str]:
            # Start from adjacent vertices. Self support requires a real cycle.
            pending = list(rhs.get(y, ()))
            seen = set()
            while pending:
                u = pending.pop()
                if u not in seen:
                    seen.add(u)
                    pending.extend(rhs.get(u, ()))
            return seen

        closure = {s: ancestors(s) for s in targets | self.states}
        facts = set()
        for y in targets:
            facts.update(Fact(u, y) for u in closure[y])
            for s in (closure[y] | {y}) & self.states:
                facts.update(Fact(u, y, "initial") for u in sources.get(s, ()))
                for u in closure[s]:
                    facts.add(Fact(u, y, "memory"))
                    if s != y and s != u:
                        facts.add(Fact(u, y, "delayed_path"))
        return frozenset(facts)


def public_clauses(contract: dict) -> tuple[tuple[Clause, ...], frozenset[Fact]]:
    """Use requirements verbatim, leaving a generic input's destination open."""
    targets = frozenset(contract["targets"])
    clauses = [
        frozenset(Fact(u, y) for y in targets)
        for u in sorted(contract.get("required_inputs", ()))
    ]
    for p in contract.get("required_paths", ()):
        if p["kind"] not in {"path", "delayed_path", "memory"}:
            raise ValueError("Unsupported path kind")
        clauses.append(frozenset({Fact(p["source"], p["target"], p["kind"])}))
    exclusions = {(u, y) for u in contract.get("forbidden_inputs", ()) for y in targets}
    if contract.get("mode") == "isolated":
        local = contract["isolated_store"]["inflow"]
        exclusions.update(
            (u, y) for u in contract["external_inputs"] if u != local for y in targets
        )
    exclusions.update(
        (p["source"], p["target"]) for p in contract.get("forbidden_paths", ())
    )
    return tuple(clauses), frozenset(
        Fact(u, y, k) for u, y in exclusions for k in ("path", "initial")
    )
