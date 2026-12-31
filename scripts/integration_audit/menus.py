"""Reconstruct the already offered joint graphs by content hash, before fitting.

Counts refer to distinct canonical graph entries per menu. No offers are
created for the fitter. We inspect the predeclared priority list, never change
it, and fail if any of the archived graph identities do not reproduce.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.feedback_paths import graph
from scripts.joint_construction import bounds, requirements, search

from .training import Histories, cone


def regenerated(history: Histories, nominations: dict) -> dict:
    """Replay the finite enumeration, using only its registered inputs."""
    b, rows = history.t.brief, history.t.rows
    joint = nominations["joint"]
    seeds = {}
    for offer in nominations["positional"]["sketches"]:
        if offer["status"] != "invited":
            continue
        name = f"q{offer['seed']}-0"
        candidate = graph.restore(b, nominations["slots"][name]["model"])
        if offer["graph"] != candidate.key:
            raise ValueError("Mismatched sketch graph")
        seeds[name] = candidate
    original = joint["ideas"]
    found = {}
    raw = search.generate(
        nominations["descriptors"],
        requirements.read(b, nominations["hints"]),
        search.directions(b, rows),
        seeds,
        bounds.observe(b, rows, clean=True),
    )
    count = 0
    for offer in raw:
        count += 1
        key = offer.model.key
        if key in found:
            continue
        record = original.get(key)
        if not record or (record["name"], record["family"], record["source"]) != (
            offer.label,
            offer.family,
            offer.source,
        ):
            raise ValueError("Cannot reconstruct original graph menu")
        found[key] = offer.model
    if original.keys() != found.keys() or count != joint["counts"]["emitted"]:
        raise ValueError("Different enumeration")
    return found


def examine(history: Histories, nominations: dict) -> dict:
    """Separate failure of generation from failure of screening or nomination."""
    joint = nominations["joint"]
    if "ideas" not in joint:
        return {"status": "no_joint_ledger"}
    found = regenerated(history, nominations)
    screen = joint["ideas"]
    b = history.t.brief
    priority = joint["priority"]
    screened = {k for k in found if "missing" in screen[k]}
    if set(priority) != screened or len(priority) != len(screened):
        raise ValueError("Unmatched screening record")
    count = Counter()
    origins = defaultdict(Counter)
    ranks = []
    picked = set(priority[: search.STRUCTURES])
    for key, model in found.items():
        count["unique"] += 1
        if "invalid" in screen[key]:
            count["invalid"] += 1
            continue
        model.validate(b)
        statuses = [history.support(y, cone(model.edges, y))["status"] for y in b.y]
        status = (
            "contradicted"
            if "contradicted" in statuses
            else "unresolved"
            if "unresolved" in statuses
            else "screened"
        )
        if key not in screened:
            count["excluded"] += 1
            count["excluded_" + status] += 1
            continue
        origins[screen[key]["source"]][status] += 1
        count["pool"] += 1
        count["pool_" + status] += 1
        if not screen[key]["missing"]:
            count["complete_" + status] += 1
        if status == "screened":
            ranks.append(1 + priority.index(key))
        if key in picked:
            count["picked"] += 1
            count["picked_" + status] += 1

    for index, key in enumerate(priority[: search.STRUCTURES]):
        for start in (0, 1):
            slot = nominations["slots"][f"j{2 * index + start:02d}"]
            candidate = graph.restore(b, slot["model"])
            if candidate != found[key] or slot["start"] != start:
                raise ValueError("Priority disagrees with fitted structure")
    return {
        "status": "checked",
        "counts": dict(count),
        "by_origin": {k: dict(v) for k, v in sorted(origins.items())},
        "descriptor_drivers": {
            d["y"]: [d["u"], *d["extra"]] for d in nominations["descriptors"]
        },
        "first_screened": min(ranks, default=None),
    }
