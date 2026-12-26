"""Signed processes for simultaneous ODEs, with no executable expression text."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import permutations

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.topology import Fact, Graph

from .public import Brief
from .questions import FUNCTIONS

MAX_FLOWS = 12
STARTS = ("stock", "signed", "zero")


@dataclass(frozen=True, order=True)
class Flow:
    """One positive or unrestricted gain multiplying a typed product."""

    effects: tuple[str, ...]
    shape: str
    factors: tuple[str, ...]
    free: bool = False

    def __post_init__(self):
        if (
            self.shape not in FUNCTIONS
            or len(self.factors) > 3
            or (self.shape != "level" and not self.factors)
            or type(self.free) is not bool
            or not 1 <= len(self.effects) <= 2
            or not all(s and s[0] in "+-" for s in self.effects)
            or len({s[1:] for s in self.effects}) != len(self.effects)
        ):
            raise ValueError("Invalid process")

    def canonical(self, replace: dict[str, str]) -> Flow:
        """Order only interchangeable multipliers and the process endpoints."""
        effects = sorted(s[0] + replace.get(s[1:], s[1:]) for s in self.effects)
        args = tuple(replace.get(v, v) for v in self.factors)
        start = int(self.shape != "level")
        return Flow(
            tuple(effects),
            self.shape,
            args[:start] + tuple(sorted(args[start:])),
            self.free,
        )

    @property
    def edges(self) -> set[tuple[str, str]]:
        return {(s, target[1:]) for target in self.effects for s in self.factors}


@dataclass(frozen=True)
class Model:
    """Simultaneously integrate y followed by z in the displayed order."""

    hidden: tuple[str, ...]
    flows: tuple[Flow, ...]

    @property
    def z(self) -> tuple[str, ...]:
        return tuple(f"z{i + 1}" for i in range(len(self.hidden)))

    @property
    def key(self) -> str:
        """Identify equal graphs with renamed latents and reordered sums."""

        def version(order):
            names = dict(zip(order, self.z, strict=True))
            return (
                tuple(self.hidden[self.z.index(s)] for s in order),
                tuple(sorted(f.canonical(names) for f in self.flows)),
            )

        starts, flows = min(version(order) for order in permutations(self.z))
        return ids.content_hash(asdict(Model(starts, flows)))

    @property
    def cost(self) -> tuple[int, ...]:
        nonlinear = sum(f.shape != "level" for f in self.flows)
        return (
            len(self.z),
            len(self.flows),
            nonlinear + sum(max(0, len(f.factors) - 1) for f in self.flows),
        )

    @property
    def edges(self) -> set[tuple[str, str]]:
        return set().union(*(f.edges for f in self.flows))

    @property
    def coupled(self) -> bool:
        return any(
            t in self.z and s != t and s.startswith(("z", "y")) for s, t in self.edges
        )

    def validate(self, brief: Brief) -> None:
        """Require equations for all states and legal graph facts."""
        if (
            not 1 <= len(self.hidden) <= 2
            or set(self.hidden) - set(STARTS)
            or not 1 <= len(self.flows) <= MAX_FLOWS
        ):
            raise ValueError("Invalid latent count, start or flow count")
        states = {*brief.y, *self.z}
        if {s[1:] for f in self.flows for s in f.effects} != states:
            raise ValueError("Missing or undeclared rate")
        if {s for f in self.flows for s in f.factors} - states - set(brief.u):
            raise ValueError("Noncausal or unbound factor")
        signatures = set()
        for flow in self.flows:
            canon = flow.canonical({})
            unit = sorted((s[1:], s[0]) for s in flow.effects)
            signs = tuple((s, k == unit[0][1]) for s, k in unit)
            signature = (signs, canon.shape, canon.factors)
            if signature in signatures:
                raise ValueError("Duplicate process up to sign")
            signatures.add(signature)
        issues = missing(brief, self.z, self.edges)
        if issues:
            raise ValueError("Missing " + ", ".join(issues))


def missing(
    brief: Brief, latent: tuple[str, ...], edges: set[tuple[str, str]]
) -> list[str]:
    """The inherited delayed-path test permits a return through a cycle."""
    facts = Graph(frozenset((*brief.y, *latent)), frozenset(edges)).support(
        frozenset(brief.y)
    )
    missed = []
    for key in (*brief.required, *latent):
        if not any(Fact(key, t) in facts for t in brief.y):
            missed.append(f"contribution of {key}")
    for s, t, kind in brief.clauses():
        if Fact(s, t, kind) not in facts:
            missed.append(f"{kind} {s} to {t}")
    return missed


def from_sketch(brief: Brief, answer: dict) -> Model:
    """After schema validation, preserve the exact signed process incidences."""
    flows = []
    for p in answer["processes"]:
        acts = [p["sign"] + p["to"]]
        if p["also"] != "none":
            acts.append(p["also"])
        if p["a"] == "one" and p["shape"] != "level":
            raise ValueError("Nonlinear transformation of constant")
        args = tuple(p[s] for s in "abc" if p[s] != "one")
        flows.append(Flow(tuple(acts), p["shape"], args).canonical({}))
    model = Model(tuple(z["initial"] for z in answer["hidden"]), tuple(flows))
    model.validate(brief)
    return model


def restore(brief: Brief, obj: dict) -> Model:
    """Reject unsupported fields or graph expansions when replaying a fit."""
    ids.exact(obj, {"flows", "hidden"})
    flows = []
    for f in obj["flows"]:
        ids.exact(f, {"effects", "shape", "factors", "free"})
        flows.append(
            Flow(tuple(f["effects"]), f["shape"], tuple(f["factors"]), f["free"])
        )
    model = Model(tuple(obj["hidden"]), tuple(flows))
    model.validate(brief)
    return model


def paths(
    edges: set[tuple[str, str]], source: str, target: str
) -> list[tuple[str, ...]]:
    """All simple paths on a small graph. Do not count target re-entry."""

    def visit(history):
        for node in sorted(t for s, t in edges if s == history[-1]):
            if node == target:
                yield (*history, node)
            elif node not in history:
                yield from visit((*history, node))

    return list(visit((source,)))


def mediation(
    edges: set[tuple[str, str]], latent: tuple[str, ...], source: str, target: str
) -> dict:
    """Exclusivity requires at least one relay and no route after deletion."""
    routes = paths(edges, source, target)
    hidden = [p for p in routes if set(p[1:-1]).intersection(latent)]
    bypass = [p for p in routes if p not in hidden]
    returns = [
        p for p in paths(edges, target, target) if set(p[1:-1]).intersection(latent)
    ]
    return {
        "relay": hidden,
        "bypass": bypass,
        "feedback": returns,
        "exclusive": bool(hidden) and not bypass,
    }
