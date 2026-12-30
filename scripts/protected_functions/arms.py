"""Share work by exact receipt identity. Protect the complete library selection."""

from __future__ import annotations

from scripts.discovery_llm import protocol as p
from scripts.function_revision import competition, trials
from scripts.scratch_transfer.registry import ARMS as OLD
from scripts.scratch_transfer.registry import REPS

from . import directions, routes
from .opportunity import Opportunity

ADDITIONAL = ("reserve", "protected", "wide_library", "wide_llm", "restart", "routed")
ARMS = (*OLD, *(f"{arm}.s{rep}" for arm in ADDITIONAL for rep in REPS))


def efforts(slots: list[dict], answer: dict | None) -> dict:
    return {
        "starts": len(slots),
        "calls": sum(s["work"]["calls"] for s in slots),
        "audits": sum(s["work"]["audits"] for s in slots),
        "deletions": sum(s["deletion"] is not None for s in slots),
        "language_starts": sum(s["source"] == "language" for s in slots),
        "logical_calls": int(answer is not None),
        "http_attempts": answer["draws"][0]["attempts"] if answer else 0,
    }


def _arm(winner, covered: bool, slots: list, answer: dict | None):
    if len(slots) > competition.SLOTS or len({s["receipt"] for s in slots}) != len(
        slots
    ):
        raise ValueError("Repeated or excessive extra trials")
    selected = trials.best(winner, slots) if slots else winner
    if slots and selected["result"]["loss"] > winner["result"]["loss"]:
        raise ArithmeticError("Lost the retained numerical incumbent")
    supported = bool(
        covered and selected and selected["review"]["grade"] == "supported"
    )
    if (
        covered
        and winner
        and winner["review"]["grade"] == "supported"
        and not supported
    ):
        raise ArithmeticError("Lost a fully supported incumbent")
    return {
        "selected": selected,
        "supported": supported,
        "slots": [r["slot"] for r in slots],
        "changed": selected is not winner,
        "extra": efforts(slots, answer),
    }


def _allocate(ledger, where, library, response):
    """The control's extra attempts are identical with and without an answer."""
    trials_by_kind = {}
    nominated = None
    if where.details["scope"] != "closed":
        if not response or where.site is None:
            raise ValueError("Missing authorized function response")
        ops = response["draws"][0]["operations"]
        nominated = directions.nominate(where.site, library["slots"], ops)
        for key, group in (("control", "library"), ("alternative", "language")):
            chosen = []
            for i, candidate in enumerate(nominated[key]):
                if group == "language" and candidate["source"] == "library":
                    index = nominated["control"].index(candidate)
                    chosen.append(trials_by_kind["library"][index])
                    continue
                picked = ledger.attempt(
                    f"extra-{group}-{i}",
                    group,
                    where.anchor,
                    where.protections,
                    directions.addition(where.site, candidate),
                )
                chosen.append(picked | {"nomination": candidate})
            trials_by_kind[group] = chosen
        if len(trials_by_kind["library"]) != len(trials_by_kind["language"]):
            raise ValueError("Mismatched opportunities")
    elif response is not None:
        raise ValueError("Unexpected language response")
    trials_by_kind.update(routes.paired(ledger, where, library["selected"]))
    return trials_by_kind, nominated


def groups(details: dict) -> dict:
    """Read the pre-fit intervention, never a fit's actual gain, to route an arm."""
    scope = details["scope"]
    if scope not in ("closed", "ordinary", "broader"):
        raise ValueError("Unknown routing scope")
    narrow = scope == "ordinary"
    full = scope != "closed"
    diagnostic = details["diagnostic"]
    if diagnostic != "inherit" and narrow:
        raise ValueError("No restart intervention on the ordinary invitations")
    return {
        "reserve": "library" if narrow else None,
        "protected": "language" if narrow else None,
        "wide_library": "library" if full else None,
        "wide_llm": "language" if full else None,
        "restart": "restart"
        if diagnostic != "inherit"
        else ("language" if full else None),
        "routed": (
            {"missing_route": "graph", "restart": "restart"}.get(
                diagnostic, "language" if full else None
            )
        ),
    }


def run(
    ledger: trials.Ledger, where: Opportunity, library: dict, response: dict | None
) -> dict:
    """One problem only. No arm may choose among alternative initial responses."""
    trials_by_kind, ranking = _allocate(ledger, where, library, response)
    decisions = {}
    active = groups(where.details)
    for key, group in active.items():
        slots = trials_by_kind[group] if group else []
        record = _arm(
            library["selected"],
            library["covered"],
            slots,
            response if group == "language" else None,
        )
        decisions[key] = record | {"group": group}
    all_slots = {r["slot"]: r for values in trials_by_kind.values() for r in values}
    if len({r["receipt"] for r in all_slots.values()}) != len(all_slots):
        raise ValueError("Aliased physical work")
    for a, b in (
        ("protected", "reserve"),
        ("wide_llm", "wide_library"),
        ("restart", "routed"),
    ):
        if decisions[a]["extra"]["starts"] != decisions[b]["extra"]["starts"]:
            raise ValueError("Different paired opportunity counts")
    return {
        "registration": ledger.plan,
        "library": library[p.SEAL] if p.SEAL in library else p.digest(library),
        "terms": ranking,
        "response": response,
        "slots": all_slots,
        "physical_extra": efforts(list(all_slots.values()), response),
        "decisions": decisions,
    }
