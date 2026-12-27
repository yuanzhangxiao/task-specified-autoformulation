"""Explain fixed equation grades without validation or reference labels."""

from __future__ import annotations

from collections import Counter

from . import paired, review


def obstacle(row):
    """Give text gaps priority over model-specific reasons for withholding support."""
    if not row["covered"]:
        return "incomplete interpretation"
    if row["supported"]:
        return "supported"
    if row["grade"] in {"bypass", "conflicting"}:
        return "conflict"
    if row["grade"] == "unresolved":
        return "insufficient witness"
    if row["grade"] == "no_claims":
        return "no obligations"
    raise ValueError("Unknown support grade")


def switches(records: dict, old: str, new: str):
    """List simultaneous obstacles jointly, so each parameter slot counts once."""
    cases = Counter()
    for entry in records.values():
        src, dst = entry[old], entry[new]
        if not src["supported"] or dst["supported"]:
            continue
        obstacles = [
            (v["role"], v["property"], v["source"], v["target"], v["status"])
            for v in dst["blocked"]
        ]
        cases[obstacle(dst), tuple(sorted(obstacles))] += 1
    return [
        {"reason": reason, "blocked": [list(r) for r in signs], "n": n}
        for (reason, signs), n in sorted(cases.items())
    ]


def describe(records):
    change = paired.transition(records)
    lost = switches(records, "previous", "current")
    gained = switches(records, "current", "previous")
    if (
        sum(r["n"] for r in lost) != change["lost"]
        or sum(r["n"] for r in gained) != change["gained"]
    ):
        raise ValueError("Inconsistent transition counts")
    return {
        "lost": lost,
        "gained": gained,
        "counts": {
            name: dict(Counter(obstacle(v[name]) for v in records.values()))
            for name in ("previous", "current")
        },
    }


def attach(systems, studies):
    """Reuse the original pairing and verify each system before aggregation."""
    for system in systems:
        key = system["key"]
        original = review.restored(studies[0].src.folder, key)
        for m, s in zip(("paired", "direct"), studies, strict=True):
            records = paired.compare(original, s.selection(key))
            result = system["analysis"][m]
            if paired.transition(records) != result["transitions"]:
                raise ValueError("Different already fitted equations")
            result["explanation"] = describe(records)
