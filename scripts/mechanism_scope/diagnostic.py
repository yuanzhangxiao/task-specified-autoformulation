"""Classify the old obstacles on frozen equations without changing any checks."""

from __future__ import annotations

from collections import Counter

from scripts.formal_evaluation import identity as ids

from . import propositions, wording

PLAN = ids.PROJECT / "docs/PHASE_C_MECHANISM_SCOPE_DIAGNOSIS.md"


def inspect(earlier: dict, reference: dict) -> dict:
    """Only use prior blocked predicates, retaining every unresolved item."""
    entries = []
    for item in earlier["blocked"]:
        key = propositions.identity(item | {"kind": item["property"]})
        status = reference.get(key, {}).get("reference")
        role = (
            wording.role(status)
            if status not in (None, "uncertain")
            else ("unmatched" if status is None else "uncertain")
        )
        entries.append({**item, "independent": status, "role_in_text": role})
    roles = {e["role_in_text"] for e in entries}
    if earlier["supported"]:
        if entries or not earlier["covered"]:
            raise ValueError("Inconsistent earlier endorsement")
        result = "already supported"
    elif not earlier["covered"] or not roles or roles - {"required", "optional"}:
        result = "insufficient comparison"
    elif "required" in roles:
        result = "required obstacle remains"
    else:
        result = "only optional obstacles"
    return {"conclusion": result, "blockers": entries}


def assess(data: dict):
    """Compare the full initial panel and the selected subset, without double counts."""
    all_items = []
    for system in data["systems"]:
        cases = system["initial_review"]
        old = system["table"]["previous_revision/primary"]
        selected = system["trials"][old["key"]]["label"]
        if not cases[selected]["initial"]:
            raise ValueError("Previous selection not in original review")
        ref = propositions.indexed(
            r for r in data["clauses"]["claims"]["rows"] if r["key"] == system["key"]
        )
        for tag, item in sorted(cases.items()):
            if item["initial"]:
                report = inspect(item["previous"], ref)
                item["diagnosis"] = report
                all_items.append(
                    {
                        **report,
                        "key": system["key"],
                        "id": tag,
                        "selected": selected == tag,
                        "equation_review": item["reference"]["verdict"],
                    }
                )
    parts = {}
    for name, rows in [
        ("initial", all_items),
        ("selected", [r for r in all_items if r["selected"]]),
    ]:
        counts = Counter(r["conclusion"] for r in rows)
        parts[name] = {
            "n": len(rows),
            "counts": dict(counts),
            "by_review": {
                label: dict(
                    Counter(
                        r["equation_review"] for r in rows if r["conclusion"] == label
                    )
                )
                for label in sorted(counts)
            },
        }
    return {"plan": ids.sha(PLAN), "panels": parts, "rows": all_items}
