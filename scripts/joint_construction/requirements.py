"""Use public signed clauses as search constraints on individual model graphs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise, product
from math import prod

from scripts.feedback_paths.graph import Flow, Model, mediation, paths
from scripts.feedback_paths.public import Brief

from .bounds import Observations, nonnegative

BOTH = frozenset({-1, 1})


@dataclass(frozen=True, order=True)
class Need:
    kind: str
    source: str
    target: str


def read(brief: Brief, claims: list[dict]) -> tuple[Need, ...]:
    """No system labels, prompt string matching, or knowledge of fitted equations."""
    out = set()
    for c in claims:
        k = Need(c["kind"], c["source"], c["target"])
        if k.source not in brief.keys or k.target not in brief.y:
            raise ValueError("Unknown scientific endpoint")
        out.add(k)
    return tuple(sorted(out))


def coverage(brief: Brief, reading: dict) -> dict:
    """Check citation coverage separately, without changing the extraction.

    Use the public format's task section and requirement bullets. Abstain for
    unsupported formatting instead of assuming every sentence was covered.
    """
    lines = brief.text.splitlines()
    headings = [i for i, x in enumerate(lines) if x.strip().startswith("A. ")]
    stops = [i for i, x in enumerate(lines) if x.strip().startswith("B. ")]
    marked = set()
    if headings and stops and headings[0] < stops[0]:
        marked = {
            f"L{i + 1}"
            for i in range(headings[0] + 1, stops[0])
            if lines[i].strip().startswith(("- ", "* ", "• "))
        }
    citations = set()
    for c in reading["claims"]:
        idx = c["citation"]
        if (
            not idx.startswith("L")
            or not idx[1:].isdigit()
            or not 1 <= int(idx[1:]) <= len(lines)
            or lines[int(idx[1:]) - 1].strip() != c["quote"]
        ):
            raise ValueError("Lost public citation")
        citations.add(idx)
    complete = bool(
        marked
        and marked <= citations
        and not reading["missing"]
        and not reading["uncovered"]
    )
    return {
        "cited_all_bullets": complete,
        "unbound": sorted(marked - citations),
        "format_detected": bool(marked),
    }


def directions(flow: Flow, symbol: str, safe: set[str]) -> frozenset[int]:
    """Overapproximate the sign of a factor derivative; never fix a fitted gain."""
    if flow.free or flow.shape == "sin" or set(flow.factors) - safe - {symbol}:
        return BOTH
    first = flow.factors[0]
    if flow.factors.count(symbol) > 1 and symbol not in safe:
        return BOTH
    if first == symbol and flow.shape in {"inhibit", "hill"}:
        if symbol not in safe or flow.factors.count(symbol) > 1:
            return BOTH
        if flow.shape == "inhibit":
            return frozenset({-1})
    return frozenset({1})


def possible(model: Model, obs: Observations) -> dict[tuple[str, str], set[int]]:
    """Potential partial signs. Opposed, unscaled terms may cancel after fitting."""
    safe = nonnegative(model, obs)
    signs = {}
    for f in model.flows:
        for u in f.factors:
            for end in f.effects:
                direction = 1 if end[0] == "+" else -1
                signs.setdefault((u, end[1:]), set()).update(
                    direction * v for v in directions(f, u, safe)
                )
    return signs


def path_signs(route: tuple[str, ...], signs: dict) -> set[int]:
    return {prod(v) for v in product(*(signs[ab] for ab in pairwise(route)))}


def can_transfer(model: Model, claim: Need, signs: dict, safe: set[str]) -> bool:
    """A single term must deplete one stock and supply a positive downstream path."""
    s, t = claim.source, claim.target
    for f in model.flows:
        if len(f.effects) != 2 or s not in f.factors or f.shape in ("sin", "inhibit"):
            continue
        if not set(f.factors) <= safe or f.effects[0][0] == f.effects[1][0]:
            continue
        for end in f.effects:
            if end[0] != "-" and not f.free:
                continue
            z = end[1:]
            other = next(v[1:] for v in f.effects if v != end)
            if z not in model.z or z not in f.factors or s in (z, other):
                continue
            tails = [(t,)] if other == t else paths(model.edges, other, t)
            if (
                -1 in signs[s, z]
                and 1 in signs[s, other]
                and 1 in signs[z, other]
                and any(
                    not {s, z}.intersection(r) and 1 in path_signs(r, signs)
                    for r in tails
                )
            ):
                return True
    return False


def gaps(model: Model, needs: tuple[Need, ...], obs: Observations) -> tuple[Need, ...]:
    """Search priorities only. Simultaneous path signs still need fitted checks."""
    signs = possible(model, obs)
    safe = set(obs.nonnegative) | {
        z for z, k in zip(model.z, model.hidden, strict=True) if k == "stock"
    }

    def supports(n: Need):
        k, s, t = n.kind, n.source, n.target
        if k == "adaptation":
            return True  # Requires a rollout. A graph alone gives no credit.
        if k in {"increases_rate", "decreases_rate"}:
            return (1 if k == "increases_rate" else -1) in signs.get((s, t), set())
        if k == "limited_production":
            return can_transfer(model, n, signs, safe)
        if k == "shared_loss":
            return any(
                {t, z} <= set(f.factors)
                and {"-" + t, "-" + z} == set(f.effects)
                and f.shape != "sin"
                and set(f.factors) <= safe
                for f in model.flows
                for z in model.z
            )
        routes = mediation(model.edges, model.z, s, t)
        if k == "exclusive_relay":
            return routes["exclusive"]
        if k not in {
            "hidden_relay",
            "positive_relay",
            "negative_relay",
            "positive_loop",
            "negative_loop",
            "return_loop",
        }:
            raise ValueError("Unknown scientific requirement")
        wanted = (
            1 if k.startswith("positive") else -1 if k.startswith("negative") else 0
        )
        return any(
            not wanted or wanted in path_signs(p, signs) for p in routes["relay"]
        )

    return tuple(n for n in needs if not supports(n))
