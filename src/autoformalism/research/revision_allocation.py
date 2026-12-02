"""Allocate full fits among equation revisions using fitting-event profiles."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from re import fullmatch
from typing import Literal

Policy = Literal["screen", "explore", "profile", "unary"]
POLICIES: tuple[Policy, ...] = ("screen", "explore", "profile", "unary")


def allocate(
    nomination: Mapping,
    *,
    width: int = 2,
    policy: Policy = "explore",
    contradictions: Mapping[str, str] | None = None,
) -> dict:
    """Assign a bounded number of nonlinear fits, leaving the incumbent available.

    The input contains only the generator's fitting-event evidence. A contradiction
    maps a generated candidate to the SHA-256 of a verified family-wide proof supplied
    by the caller. Finite profiles can support fitting and establish a rank. They
    cannot establish that the entire family is infeasible.

    Keep supported candidates in their original order. While fitting discrepancies
    persist, explore newly generated cross-source dependences first, visiting each
    affected source before taking another direction for the same source. Unoccupied
    slots may then go to unary forms. Controls fill spare slots by evidence rank, by
    unary profiles, or leave them unspent. Width counts only nonlinear fits.
    """
    if type(width) is not int or width < 0 or policy not in POLICIES:
        raise ValueError("Require a nonnegative fit budget and a registered policy")
    blocked = dict(contradictions or {})
    generated = tuple(nomination["generated"])
    supported = tuple(nomination["supported"])
    generated_set = set(generated)
    if len(generated_set) != len(generated) or (
        len(set(supported)) != len(supported) or not set(supported) <= generated_set
    ):
        raise ValueError(
            "Generated and supported candidates must be unique and aligned"
        )
    if not set(blocked) <= generated_set or any(
        not isinstance(v, str) or not fullmatch(r"[0-9a-f]{64}", v)
        for v in blocked.values()
    ):
        raise ValueError("Hard exclusions require a proof receipt for a generated edit")
    parents = nomination["triggers"].values()
    passed = [p["passed"] for p in parents]
    if any(type(p) is not bool for p in passed):
        raise ValueError("Each fitting witness must declare its outcome")
    candidates = nomination["candidates"]
    ranks = {}
    for key in generated:
        item = candidates[key]
        rank = item["rank"]
        source = item["source"]
        modifier = item["modifier"]
        if (
            item["id"] != key
            or not isinstance(source, str)
            or not source
            or (
                modifier is not None
                and (
                    not isinstance(modifier, str) or not modifier or modifier == source
                )
            )
            or not rank
            or not all(math.isfinite(v) for v in rank)
            or type(item["resolved"]) is not bool
        ):
            raise ValueError("Invalid generated edit, profile rank or resolution")
        ranks[key] = tuple(rank)
    if len({len(v) for v in ranks.values()}) > 1:
        raise ValueError("Candidate ranks must have matching coordinates")

    unresolved = any(not p for p in passed)
    available = generated_set - blocked.keys()
    chosen = [k for k in supported if k in available][:width] if unresolved else []
    allocation = dict.fromkeys(chosen, "supported")
    if (
        policy != "screen"
        and unresolved
        and not any(candidates[k]["resolved"] for k in chosen)
    ):
        alternatives = available - set(chosen)
        if policy == "unary":
            alternatives = {
                k for k in alternatives if candidates[k]["modifier"] is None
            }
        counts = Counter(candidates[k]["source"] for k in chosen)
        while len(chosen) < width and alternatives:

            def priority(k: str) -> tuple:
                unary = candidates[k]["modifier"] is None
                if policy == "explore":
                    return (unary, counts[candidates[k]["source"]], ranks[k], k)
                return (ranks[k], not unary, k)

            key = min(alternatives, key=priority)
            chosen.append(key)
            allocation[key] = "exploratory"
            counts[candidates[key]["source"]] += 1
            alternatives.remove(key)

    return {
        "policy": policy,
        "width": width,
        "selected": chosen,
        "allocation": allocation,
        "contradictions": dict(sorted(blocked.items())),
        "unused_slots": width - len(chosen),
        "incumbent_retained": True,
    }
