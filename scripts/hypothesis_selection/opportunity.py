"""Find a small, checkable reason why no fit supports all desired properties.

This reporting step is separate from selection and has no access to scores.
"""

from __future__ import annotations


def joint(masks: list[int], indices: list[int], universe: int) -> int:
    out = universe
    for j in indices:
        out &= masks[j]
    return out


def inspect(masks: list[int], slots: list[str]) -> dict:
    """Find one inclusion-minimal empty intersection and member-deletion witnesses."""
    universe = (1 << len(slots)) - 1
    if len(set(slots)) != len(slots) or any(m < 0 or m > universe for m in masks):
        raise ValueError("Inconsistent fitting universe")
    if not slots or not masks:
        return {
            "status": "no_fits" if not slots else "no_claims",
            "count": None,
            "blocking": [],
            "witnesses": {},
        }
    current = list(range(len(masks)))
    survivors = joint(masks, current, universe)
    if survivors:
        return {
            "status": "available",
            "count": survivors.bit_count(),
            "blocking": [],
            "witnesses": {},
        }
    # A singleton obstruction is more informative when available. Otherwise
    # prefer earlier conditions when multiple minimal conflicts exist.
    if 0 in masks:
        current = [masks.index(0)]
    else:
        for i in reversed(range(len(masks))):
            trial = [j for j in current if j != i]
            if not joint(masks, trial, universe):
                current = trial
    examples = {}
    for i in current:
        pool = joint(masks, [j for j in current if j != i], universe)
        if not pool or pool & masks[i]:
            raise ValueError("Invalid minimality witness")
        # The first set bit is deterministic in canonical slot order.
        examples[str(i)] = slots[(pool & -pool).bit_length() - 1]
    return {
        "status": "single" if len(current) == 1 else "combination",
        "count": 0,
        "blocking": current,
        "witnesses": examples,
    }


def explain(block: dict, claims: list[dict], arm: str) -> dict:
    """Contrast failure to verify with active contradictions blocking every fit."""
    slots = sorted(block["selection"]["original"][arm]["scope"])
    verified = [0] * len(claims)
    compatible = [0] * len(claims)
    for i, slot in enumerate(slots):
        observed = block["list"][slot]["review"]["findings"]
        for j, (expected, finding) in enumerate(zip(claims, observed, strict=True)):
            if any(
                expected[k] != finding[k] for k in ("kind", "source", "target")
            ) or finding["status"] not in {"consistent", "unresolved", "conflict"}:
                raise ValueError("Wrong evidence order")
            if finding["status"] == "consistent":
                verified[j] |= 1 << i
            if finding["status"] != "conflict":
                compatible[j] |= 1 << i
    result = {
        "verified": inspect(verified, slots),
        "compatible": inspect(compatible, slots),
        "counts": [
            {"verified": v.bit_count(), "compatible": c.bit_count()}
            for v, c in zip(verified, compatible, strict=True)
        ],
    }
    if result["verified"]["count"] != len(block["sets"][arm]["supported"]) and (
        slots and claims
    ):
        raise ValueError("Joint evidence differs from the preserved roster")
    return result
