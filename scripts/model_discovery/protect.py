"""Protect binding properties against switches to an old fit as well as new edits."""

from __future__ import annotations

from scripts.verification_feedback import choices, decisions


def choose(first: dict, history: dict) -> tuple[dict, dict]:
    """Intersect with the ORIGINAL updated accuracy band. Never relax the tolerance.

    Either the old winner remains in the band, or at least one new protected
    fit lowered the minimum and is in the band. There is always a safe option.
    """
    name = first["selection"]
    result = choices.merge(first, name, history)
    candidates = first["rows"] | choices.protected(history)
    old = candidates[name]["checks"]
    full = result["complete"]
    leader = full["primary"]["key"]
    changes = {
        k: decisions.differences(old, candidates[k]["checks"]) for k in full["band"]
    }
    unsafe = {k: v for k, v in changes.items() if not v["protected"]}
    audit = {"band": full["band"], "unrestricted": leader, "excluded": unsafe}
    if leader in unsafe:
        retain = {k: candidates[k] for k in full["band"] if k not in unsafe}
        if not retain:
            raise ValueError("Missing protected incumbent or improving candidate")
        within = decisions.select(retain, first["covered"])["complete"]
        if set(within["band"]) != retain.keys() or full["primary"]["supported"]:
            raise ValueError("Protection changed the numerical band or lost support")
        # Only the incomplete numerical winner could have been unsafe. A fully
        # supported scientific alternative always retains all binding properties.
        result = result | {"complete": full | {"primary": within["primary"]}}
    return result, audit


def event_changes(before: list[dict], after: list[dict]) -> list[dict]:
    """Report gains and losses hidden by unchanged whole-claim status."""
    changes = []
    for j, (a, b) in enumerate(zip(before, after, strict=True)):
        old = a.get("evidence", {})
        new = b.get("evidence", {})
        if not old.get("expected") or not new.get("expected"):
            continue
        if old["expected"] != new["expected"]:
            raise ValueError("Mismatched training contrasts")
        for i, (s, x, y) in enumerate(
            zip(old["expected"], old["fitted"], new["fitted"], strict=True)
        ):
            if s and (x == s) != (y == s):
                changes.append(
                    {
                        "finding": j,
                        "contrast": i,
                        "direction": s,
                        "was_matched": x == s,
                        "now_matched": y == s,
                    }
                )
    return changes
