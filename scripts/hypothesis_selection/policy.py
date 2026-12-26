"""Exact scientific selection over an already budgeted set of training fits."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

from scripts.feedback_paths.audit import Profile
from scripts.formal_evaluation import identity as ids

RULES = ("original", "earlier", "protected", "near")
RANK = {"conflict": 0, "unresolved": 1, "consistent": 2}


def signature(profile: Profile, grades: list[dict]) -> str:
    """Preserve signed topology and claim outcomes up to latent permutation.

    The admitted replacement grammar bounds the number of new hidden
    coordinates at two. No scientific name or numerical score is hashed.
    """

    def form(order):
        names = {k: f"z{i}" for i, k in enumerate(order, 1)}
        return sorted(
            (names.get(s, s), names.get(t, t), profile.active.get((s, t), "inactive"))
            for s, t in profile.declared
        )

    return ids.content_hash(
        {
            "hidden": len(profile.latent),
            "effects": min(form(p) for p in itertools.permutations(profile.latent)),
            "shared_removals": sorted(profile.losses or ()),
            "grades": [(v["status"], v["veto"]) for v in grades],
        }
    )


@dataclass(frozen=True)
class Candidate:
    key: str
    loss: float
    cost: tuple[int, ...]
    pattern: str
    findings: tuple[dict, ...]
    earlier: tuple[dict, ...]

    def __post_init__(self):
        if not self.key or not math.isfinite(self.loss) or self.loss < 0:
            raise ValueError("Invalid fitting loss or key")
        for g in (*self.findings, *self.earlier):
            if g["status"] not in RANK or (
                g["veto"]
                and (g["kind"] != "exclusive_relay" or g["status"] != "conflict")
            ):
                raise ValueError("Impossible evidence grade")

    def evidence(self, rule: str):
        return self.earlier if rule == "earlier" else self.findings

    def veto(self, rule: str) -> bool:
        return any(g["veto"] for g in self.evidence(rule))

    def penalties(self, rule: str) -> tuple[int, int]:
        labels = [g["status"] for g in self.evidence(rule)]
        return labels.count("conflict"), labels.count("unresolved")

    def grade(self, rule: str) -> str:
        if not self.evidence(rule):
            return "no_claims"
        conflicts, uncertain = self.penalties(rule)
        if self.veto(rule):
            return "bypass"
        if conflicts:
            return "conflicting"
        return "unresolved" if uncertain else "supported"

    def simplicity(self):
        return self.key != "parent", self.cost, self.loss, self.key


def band(pool: list[Candidate]) -> list[Candidate]:
    """One global near-minimum band in the given set. No pairwise chaining."""
    best = min(row.loss for row in pool)
    return [row for row in pool if row.loss <= best + max(0.0001, 0.05 * best)]


def _validate(pool: list[Candidate]):
    if len({c.key for c in pool}) != len(pool):
        raise ValueError("Duplicate slot")
    for rule in ("earlier", "protected"):
        if (
            len(
                {
                    tuple(
                        (v["kind"], v["source"], v["target"]) for v in c.evidence(rule)
                    )
                    for c in pool
                }
            )
            > 1
        ):
            raise ValueError("Incomparable evidence")


def choose(pool: list[Candidate], rule: str) -> dict:
    """Separate operational prediction from support for the mechanistic reading."""
    _validate(pool)
    if rule not in RULES:
        raise ValueError("Unknown selector")
    if not pool:
        return {
            "key": "numerical_only",
            "loss": None,
            "scope": [],
            "blocked": [],
            "tier": [],
            "band": [],
            "in_original_band": False,
            "all_vetoed": False,
            "reading": "no_model",
            "common": "no_model",
        }
    original = band(pool)
    scope = original if rule == "near" else pool
    usable = [c for c in scope if not c.veto(rule)]
    guarded = rule != "original" and bool(usable)
    if guarded:
        penalties = min(c.penalties(rule) for c in usable)
        tier = [c for c in usable if c.penalties(rule) == penalties]
        finalists = tier if rule == "near" else band(tier)
    else:
        # There is always a numerical comparator when an eligible equation exists.
        tier, finalists = (pool if rule == "original" else []), original
    winner = min(finalists, key=Candidate.simplicity)
    return {
        "key": winner.key,
        "loss": winner.loss,
        "scope": sorted(c.key for c in scope),
        "blocked": sorted(c.key for c in scope if rule != "original" and c.veto(rule)),
        "tier": sorted(c.key for c in tier),
        "band": sorted(c.key for c in finalists),
        "in_original_band": winner in original,
        "all_vetoed": rule != "original" and not usable,
        "reading": winner.grade(rule),
        "common": winner.grade("protected"),
    }


def _dominates(x: Candidate, y: Candidate) -> bool:
    """Compare each new claim separately. Never trade one claim against another."""
    if x.loss > y.loss or (x.veto("protected") and not y.veto("protected")):
        return False
    a, b = ([RANK[v["status"]] for v in row.findings] for row in (x, y))
    return all(i >= j for i, j in zip(a, b, strict=True)) and (
        x.loss < y.loss or a != b or x.veto("protected") != y.veto("protected")
    )


def portfolio(pool: list[Candidate]) -> dict:
    """Keep a fit per signed hypothesis and the exact error/evidence frontier."""
    _validate(pool)
    groups = defaultdict(list)
    for c in pool:
        groups[c.pattern].append(c)
    return {
        "hypotheses": {
            name: {
                "representative": min(band(rows), key=Candidate.simplicity).key,
                "members": sorted(c.key for c in rows),
            }
            for name, rows in sorted(groups.items())
        },
        "frontier": sorted(
            c.key for c in pool if not any(_dominates(other, c) for other in pool)
        ),
        "supported": sorted(c.key for c in pool if c.grade("protected") == "supported"),
    }
