"""Compare a frozen public reading with its reference, after all model calls."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import product

from autoformalism.research.short_specification import compile_reading
from autoformalism.staged_topology import content_hash
from scripts.score_staged_reader import independent


def _meaning(statements: Iterable[dict]) -> set[tuple[str, str]]:
    """Include consequences of each required influence, ignoring repetitions.

    A delayed path also provides a path. Only drop a qualifier on an already
    required influence, never combine two paths into a more specific one.
    Permissions, prohibitions and other mechanisms retain every field.
    """
    effects = set()
    for statement in statements:
        force, rel = statement["force"], statement["relation"]
        if force == "required" and rel["type"] == "influence":
            for delay, feedback in product(
                {rel["delay"], "unspecified"}, {rel["feedback"], "unspecified"}
            ):
                effect = rel | {"delay": delay, "feedback": feedback}
                effects.add((force, content_hash(effect)))
        else:
            effects.add((force, content_hash(rel)))
    return effects


def score(parsed: dict, label: dict) -> dict:
    """Separate selected sentences, literal claims and scientific requirements.

    The selected reader flags any failed selector call in its issues. An
    explicit empty list is a valid reading even before consulting the label.
    This exception never changes the construction admission policy.
    """
    contract = compile_reading(parsed)
    row = independent(contract, label)
    statements = list(contract["statements"].values())
    selected = {line for s in statements for line in s["evidence"]}
    expected = {line for s in row["expected"] for line in s["evidence"]}
    same = _meaning(statements) == _meaning(row["expected"])
    return row | {
        "abstained": not row["accepted"],
        "content_match": row["hidden"] and same,
        "semantic": row["accepted"] and row["hidden"] and same,
        "selector_exact": selected == expected
        and "selection incomplete" not in parsed["issues"],
        "selected_lines": len(selected),
        "expected_lines": len(expected),
        "correct_lines": len(selected & expected),
    }
