"""Convert untrusted nominations to indexed graph choices. No evaluation rows."""

from __future__ import annotations

from collections.abc import Iterable

from autoformalism.staged_topology import content_hash
from scripts.protected_rehearsal import policy

from .graph import Link

SLOTS = 4
RESERVED = 2


def roles(formal: dict) -> list[list]:
    """Endpoints express obligations. Signs here describe one reduced realization."""
    result = []
    for item in formal["mechanisms"]:
        if item["kind"] == "delayed_removal":
            y = item["measured_rate"]
            result.append([item["source"], y or item["stock"], 1 if y else -1])
        elif item["kind"] in ("path", "memory", "delayed_path"):
            result.append([item["source"], item["target"], 0])
        else:
            raise ValueError("No single-state audit for this mechanism")
    return result


def audit(reply: dict, formal: dict) -> dict:
    """Distinguish written requirements, proposed mechanisms and their signs."""
    wanted = roles(formal)
    pairs = {(u, y) for u, y, _ in wanted}
    seen = set()
    errors = []
    for i, item in enumerate(reply["states"]):
        pair = item["driver"], item["target"]
        if item["basis"] == "required" and pair not in pairs:
            errors.append(i)
        seen.add(Link(*pair, {"raises": 1, "lowers": -1}[item["effect"]]))
    return {
        "wanted": wanted,
        "pair": [any(d == x and t == y for d, t, _ in seen) for x, y, _ in wanted],
        "hit": [
            any(d == x and t == y and (s == 0 or s == v) for d, t, v in seen)
            for x, y, s in wanted
        ],
        "extra_required": errors,
        "repeated_pairs": len(reply["states"]) - len({s[:2] for s in seen}),
    }


def proposals(replies: list[dict], names: dict, document: str) -> dict[Link, list]:
    """Only the tuple, never the prose, goes to compilation or fitting."""
    indices = {v: k for k, v in names.items()}
    if len(indices) != len(names):
        raise ValueError("Ambiguous channel binding")
    support = {}
    for reply in replies:
        if reply["document"] != document:
            raise ValueError("Wrong public document")
        if reply["mode"] != "guided" or reply["status"] != "valid":
            continue
        for j, state in enumerate(reply["states"]):
            link = Link(
                indices[state["driver"]],
                indices[state["target"]],
                {"raises": 1, "lowers": -1}[state["effect"]],
            )
            support.setdefault(link, []).append([reply["seed"], j])
    return support


def label(link: Link) -> str:
    return content_hash(list(link))[:20]


def classify(panel: dict, suggestions: dict[Link, list]) -> list[dict]:
    """Record which proposals matched the fitted field or earned a new trial."""
    out = []
    for link, citations in suggestions.items():
        found = [e for e in panel["existing"] if (e["driver"], e["target"]) == link[:2]]
        match = [i for i, e in enumerate(panel["offers"]) if tuple(e["link"]) == link]
        if found:
            code = (
                "same_sign"
                if any(e["sign"] == link.sign for e in found)
                else "other_or_unknown_sign"
            )
        elif match:
            code = "candidate"
        else:
            code = "screened_out"
        out.append(
            {
                "link": list(link),
                "citations": citations,
                "matched_states": found,
                "role": code,
                "rank": 1 + match[0] if match else None,
            }
        )
    return out


def shortlist(
    panel: dict, proposed: dict[str, dict[Link, list]]
) -> dict[str, list[str]]:
    """Reserve slots once per directed pair. All ties use the numerical order."""
    order = [Link(*o["link"]) for o in panel["offers"]]
    if len({label(link) for link in order}) != len(order):
        raise ValueError("Repeated graph or label collision")

    def unique(options: Iterable[Link], k: int) -> list[Link]:
        chosen = {}
        for link in options:
            chosen.setdefault(link[:2], link)
            if len(chosen) == k:
                break
        return list(chosen.values())

    arms = {"algorithm": unique(order, SLOTS)}
    for name, links in proposed.items():
        nominations = unique((t for t in order if t in links), SLOTS)
        arms[name + "_only"] = nominations
        arms[name + "_hybrid"] = unique([*nominations[:RESERVED], *order], SLOTS)
    return {k: [label(link) for link in v] for k, v in arms.items()}


def band(a: float, b: float) -> float:
    """Symmetric version of the existing simplicity margin."""
    return max(policy.ABS, policy.REL * min(a, b))


def choose(
    ids: list[str], results: dict, nominated: set[str], *, protect: bool
) -> dict:
    """Mark an empty diagnostic explicitly, without counting a fallback as a fit."""
    trials = []
    for k in ids:
        for j, check in enumerate(results[k]["checks"]):
            if not check["executable"] or (protect and check["issues"]):
                continue
            if not protect and k not in nominated:
                continue
            trials.append((check["nmse"], k, j))
    if not trials:
        return {"id": None, "from_proposal": False, "step": None}
    best = min(trials)[0]
    if protect:
        preferred = [
            r for r in trials if r[1] in nominated and r[0] - best <= band(best, r[0])
        ]
        if preferred:
            trials = preferred
    _, key, step = min(trials)
    return {"id": key, "from_proposal": key in nominated, "step": step}


def selection(
    panel: dict, proposed: dict[str, dict[Link, list]], results: dict
) -> dict:
    """Make every training decision before any validation prediction."""
    slots = shortlist(panel, proposed)
    if set(results) != {k for s in slots.values() for k in s}:
        raise ValueError("Fit receipts do not match the requested trials")
    choices = {"frozen": choose([], results, set(), protect=True)}
    cost = {}
    for arm, ids in slots.items():
        owner, _, kind = arm.partition("_")
        nominated = {label(link) for link in proposed.get(owner, {})}
        choices[arm] = choose(ids, results, nominated, protect=True)
        cost[arm] = {
            "fits": len(ids),
            "nominated": sum(k in nominated for k in ids),
            "calls": sum(results[k]["optimum"]["calls"] for k in ids),
            "auxiliary_integrations": sum(
                results[k]["optimum"]["auxiliary_integrations"] for k in ids
            ),
            "review_integrations": sum(
                check["integrations"] for k in ids for check in results[k]["checks"]
            ),
        }
        if kind == "only":
            choices[owner + "_diagnostic"] = choose(
                ids, results, nominated, protect=False
            )
    return {
        "shortlist": slots,
        "decisions": choices,
        "cost": cost,
        "proposals": {k: classify(panel, v) for k, v in proposed.items()},
    }
