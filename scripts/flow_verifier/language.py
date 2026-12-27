"""Compile cited statements into predicates with bound participants.

A role names a channel in the public contract or quantifies over intermediate
states. Names, comments, examples and identifiers never enter predicate tests.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import clauses

MODES = frozenset({"required", "forbidden", "optional"})
PRIMITIVES = frozenset({"weakening", "negative_path", "path"})
CHAINS = frozenset({"route_via", "gain_via", "removal_via"})
LOCAL = frozenset({"common_loss", "weakening", "removal_via"})
DRIVEN = frozenset(
    {"exclusive_production", "accumulated_opposition", "opposing_recovery"}
)
PROPERTIES = PRIMITIVES | CHAINS | LOCAL | DRIVEN


def line_text(x: object) -> bool:
    return isinstance(x, str) and 0 < len(x.strip()) <= 4096


@dataclass(frozen=True, order=True)
class Claim:
    kind: str
    source: str
    target: str
    actor: str
    role: str = "required"

    def __post_init__(self) -> None:
        if (
            not all(line_text(x) for x in vars(self).values())
            or self.role not in MODES
            or self.kind not in PROPERTIES
            or (self.actor == "none") != (self.kind in PRIMITIVES)
            or self.actor in {self.source, self.target}
            or (self.source == self.target) != (self.kind in LOCAL)
        ):
            raise ValueError("Malformed claim or scope")

    def bind(self, inputs: Iterable[str], targets: Iterable[str]) -> None:
        u, y = set(inputs), set(targets)
        if (
            u & y
            or {"internal", "none"} & (u | y)
            or self.source not in u | y
            or self.target not in y
            or self.actor not in y | {"internal", "none"}
            or (self.kind in DRIVEN and self.source not in u)
        ):
            raise ValueError("Unknown or incompatible channel role")

    @classmethod
    def read(cls, raw: dict, inputs, targets) -> Claim:
        if not isinstance(raw, dict):
            raise ValueError("Invalid scoped predicate")
        ids.exact(raw, {"kind", "source", "target", "actor", "role"})
        claim = cls(**raw)
        claim.bind(inputs, targets)
        return claim


@dataclass(frozen=True)
class Line:
    citation: str
    claims: tuple[Claim, ...]
    remaining: tuple[str, ...]
    diagnostic: bool


@dataclass(frozen=True)
class Program:
    """Public admissibility and scientific statements have separate tests."""

    lines: tuple[Line, ...]

    @property
    def binding(self) -> tuple[tuple[str, Claim], ...]:
        return tuple(
            (line.citation, q)
            for line in self.lines
            for q in line.claims
            if q.role != "optional"
        )

    @property
    def covered(self) -> bool:
        return bool(self.binding) and all(
            not line.remaining and any(c.role != "optional" for c in line.claims)
            for line in self.lines
        )


def compile_text(
    bullets: dict[str, str],
    speclines: dict,
    inputs: tuple[str, ...],
    targets: tuple[str, ...],
) -> Program:
    """Bind every statement, without grading a free-text interpretation."""
    if (
        not isinstance(speclines, dict)
        or not bullets
        or bullets.keys() != speclines.keys()
        or len(bullets) > 128
    ):
        raise ValueError("Account for every requirement")
    lines = []
    roles: dict[tuple, str] = {}
    for ref, statement in sorted(bullets.items()):
        record = speclines[ref]
        if not isinstance(record, dict):
            raise ValueError("Malformed requirement")
        ids.exact(record, {"quote", "claims", "remaining", "size", "explanation"})
        entries = record["claims"]
        remaining = record["remaining"]
        if (
            not line_text(statement)
            or record["quote"] != statement
            or not line_text(record["explanation"])
            or not isinstance(entries, list)
            or len(entries) > 32
            or not isinstance(remaining, list)
            or len(remaining) > 32
            or not all(map(line_text, remaining))
            or not (entries or remaining)
            or record["size"] not in ("none", "diagnostic")
        ):
            raise ValueError(f"Invalid reading or citation for {ref}")
        claims = tuple(sorted(Claim.read(x, inputs, targets) for x in entries))
        if len(set(claims)) != len(claims):
            raise ValueError("Repeated property")
        for q in claims:
            key = q.kind, q.source, q.target, q.actor
            if roles.setdefault(key, q.role) != q.role:
                raise ValueError("Inconsistent modalities")
        size = record["size"] == "diagnostic"
        if size and not any(q.kind == "opposing_recovery" for q in claims):
            raise ValueError("Missing response scope")
        lines.append(Line(ref, claims, tuple(remaining), size))
    for (kind, s, t, actor), role in roles.items():
        if role != "required":
            continue
        if (
            actor not in ("internal", "none")
            and roles.get((kind, s, t, "internal")) == "forbidden"
        ):
            raise ValueError("Forbidden existential witness")
        if (
            kind in {"route_via", "gain_via", "negative_path"}
            and roles.get(("path", s, t, "none")) == "forbidden"
        ):
            raise ValueError("Forbidden required path")
        if kind == "gain_via" and any(
            roles.get(("route_via", s, t, a)) == "forbidden"
            for a in {actor, "internal"}
        ):
            raise ValueError("Forbidden required relay")
    return Program(tuple(lines))


def compile_program(b: Brief, supplied: dict) -> Program:
    """The only place that reads mechanism prose before the verifier runs."""
    anchors = clauses.statements(b)
    if any(not v.startswith(("- ", "* ", "• ")) for v in anchors.values()):
        raise ValueError("Missing bullet")
    return compile_text(
        {k: v[2:].strip() for k, v in anchors.items()}, supplied, b.u, b.y
    )
