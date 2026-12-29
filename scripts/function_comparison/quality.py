"""Audit exposure and numerical value at the level of one complete invitation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.function_revision import competition, screen

from . import finish


def difference(before: float | None, after: float | None) -> dict:
    """Use the same absolute and relative threshold on both sides of zero."""
    if before is None or after is None:
        return {"gain": None, "material": None}
    gain = before - after
    limit = screen.margin(before)
    return {"gain": gain, "material": int(gain > limit) - int(gain < -limit)}


def loss(row: dict) -> float | None:
    return row["selected"]["result"]["loss"] if row["selected"] else None


def selected(row: dict) -> dict:
    """Distinguish selected source, admission and formal support."""
    winner = row["selected"] or {}
    return {
        "source": winner.get("source"),
        "training_nmse": loss(row),
        "formal": row["supported"],
        "slot": winner.get("slot"),
        "addition": winner.get("addition"),
        "deletion": winner.get("deletion"),
        "model": row[ids.DIGEST],
        **row["work"],
    }


def opportunity(candidate: dict, comparison: dict, *, profile: str) -> dict:
    """Count unparseable replies and failed fits. A new string need not be novel."""
    (reply,) = candidate["language"]["draws"]
    proposed = [r for r in candidate["slots"] if r["source"] == "proposal"]
    pool = candidate.get("extra_directions") or {}
    directions = [v for v in pool.get("ranked", []) if v["eligible"]]
    accepted = [r for r in proposed if r["admissible"]]
    leader = candidate["selected"]
    if (
        len(proposed) > competition.SLOTS
        or len(candidate["slots"]) > 1 + 2 * competition.SLOTS
        or candidate["work"]["proposed_starts"] != len(proposed)
        or bool(leader["source"] == "proposal") != bool(leader in accepted)
        or any(
            r["addition"]["term"]["operation"] not in reply["operations"]
            for r in proposed
        )
    ):
        raise ValueError("Invalid attribution or mismatched budget")
    work = [
        {
            "term": r["addition"]["term"],
            "receipt": r["receipt"],
            "nmse": r["result"]["loss"] if r["result"] else None,
            "qualified": bool(r["result"]),
            "admissible": r["admissible"],
            "reasons": r["reasons"],
            "work": r["work"],
        }
        for r in proposed
    ]
    return {
        "profile": profile,
        "request": reply["request"],
        "attempts": reply["attempts"],
        "finish": reply["finish"],
        "usage": reply["usage"],
        "parse": reply["status"],
        "operations": reply["operations"],
        "slots": reply.get("slots", {}),
        "screen_status": pool.get("issue", pool.get("coarse", {}).get("status")),
        "eligibles": len(directions),
        "trials": work,
        "selected": selected(candidate),
        "deterministic": selected(comparison),
        "qualified": sum(bool(r["result"]) for r in proposed),
        "proposals_admitted": len(accepted),
        "proposal_won": leader["source"] == "proposal",
        **difference(loss(comparison), loss(candidate)),
    }


def panel(root: Path, digest: str) -> dict:
    doc = ids.read(root / "selected.json", digest)
    rows = {}
    for task, pin in doc["decisions"].items():
        where = root / "cases" / task
        choices = ids.read(where / "choices.json", pin)
        prefix = ids.read(where / "prefix.json", choices["prefix"])
        arms = finish.read_choices(where, pin)
        if set(doc["arms"][task]) != set(arms):
            raise ValueError("Missing registered arm")
        replies = {}
        for k in prefix["profiles"]:
            standard = arms["standard." + k]
            extra = arms["expanded." + k] if prefix["broaden"] else standard
            control = arms["broad_library"] if prefix["broaden"] else arms["library"]
            if prefix["tier"] == "standard":
                if standard != extra or any(
                    control[f] != arms["library"][f]
                    for f in ("selected", "slots", "work")
                ):
                    raise ValueError("Different fits on shared standard route")
            elif standard != arms["library"]:
                raise ValueError("Unexpected standard request")
            if k in prefix["jobs"]:
                if extra["language"]["plan"] != prefix["jobs"][k]:
                    raise ValueError("Mismatched request")
                replies[k] = opportunity(extra, control, profile=k)
            elif extra != control or extra.get("language"):
                raise ValueError("Unexpected expanded request")
        rows[task] = {
            "tier": prefix["tier"],
            "stop": prefix["gate"]["reason"],
            "arms": {k: selected(v) for k, v in arms.items()},
            "opportunities": replies,
            "physical_trials": len(
                {r["receipt"] for a in arms.values() for r in a["slots"]}
            ),
        }
    return rows


def tally(replies: list[dict]) -> dict:
    """Count replies separately from their fitted arguments."""
    return {
        "invitations": len(replies),
        "attempts": sum(x["attempts"] for x in replies),
        "finished": sum(x["finish"] == "stop" for x in replies),
        "finish": dict(Counter(x["finish"] for x in replies)),
        "parsed": sum(bool(x["operations"]) for x in replies),
        "parsed_forms": sum(len(x["operations"]) for x in replies),
        "eligible": sum(x["eligibles"] > 0 for x in replies),
        "fit": sum(bool(x["trials"]) for x in replies),
        "proposed_starts": sum(len(x["trials"]) for x in replies),
        "qualified": sum(bool(x["qualified"]) for x in replies),
        "admitted": sum(bool(x["proposals_admitted"]) for x in replies),
        "won": sum(x["proposal_won"] for x in replies),
        "distinct_requests": len({x["request"] for x in replies}),
        "better": sum(x["material"] == 1 for x in replies),
        "worse": sum(x["material"] == -1 for x in replies),
    }
