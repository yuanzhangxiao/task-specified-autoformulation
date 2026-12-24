"""Translate observable signatures to sets of compatible equations, never from names."""

from __future__ import annotations

import itertools
from dataclasses import asdict

from . import composition, first, robust, selection

# Exact for positive gain, time constant, duration and step, with zero start.
# An extra stage has zero initial slope and is still catching up at shutoff.
# Doubling x gives a ratio 2(1+x)/(1+2x) under saturating reception.
OPERATORS = {
    "single": (False, False),
    "serial": (True, False),
    "saturating": (False, True),
    composition.FAMILY: (True, True),
}


def signature(kind: str) -> dict:
    """Dimensionless response invariants under each combination of operators."""
    serial, saturates = OPERATORS[kind]
    return {
        "onset": "flat_tangent" if serial else "nonzero_slope",
        "after": "rising" if serial else "declining",
        "doubling": "less_than_twice" if saturates else "twice",
    }


def compatible(item: dict) -> list[str]:
    """The family list may be empty or contain multiple entries."""
    if any(item[k] not in options for k, options in first.VALUES.items()):
        raise ValueError("Unknown signature symbol")
    return sorted(
        kind
        for kind in OPERATORS
        if all(
            item[key] in (value, "unknown") for key, value in signature(kind).items()
        )
    )


def canon(a: list[str], b: list[str]) -> tuple[str, bool]:
    if not a or not b or set(a) & set(b) or not set(a + b) <= OPERATORS.keys():
        raise ValueError("Need two disjoint nonempty sets")
    x, y = ("+".join(sorted(set(g))) for g in (a, b))
    return "|".join(sorted((x, y))), x > y


def parse_key(tag: str) -> tuple[list[str], list[str]]:
    a, b = [s.split("+") for s in tag.split("|")]
    if canon(a, b)[0] != tag:
        raise ValueError("Not a canonical comparison")
    return a, b


def classify(reply: dict) -> dict:
    if reply["status"] != "valid":
        return {"status": reply["status"]}
    a, b = (compatible(reply["pair"][label]) for label in ("A", "B"))
    if not a or not b:
        return {"status": "outside", "A": a, "B": b}
    if set(a) & set(b):
        return {"status": "overlap", "A": a, "B": b}
    tag, reversed_ = canon(a, b)
    return {"status": "distinct", "A": a, "B": b, "tag": tag, "reverse": reversed_}


def all_pairs():
    return [canon([a], [b])[0] for a, b in itertools.combinations(OPERATORS, 2)]


def candidates(context: tuple, models: dict):
    """Calculate level features using simulated outputs, even for rate mechanisms."""
    menu, name, _ = context
    out = {}
    for kind in OPERATORS:
        rec = models[kind]["fitted"]
        if not rec["curves"] or rec["warnings"]:
            continue
        out[kind] = {
            "values": [
                menu.value(w, rec["curves"][w.event_index][name]) for w in menu.index
            ],
            "gap": rec["gap"],
        }
    return out


def select(menu, features: dict, sd: float, tag: str) -> dict:
    """Require the same predicted direction across all compatible realizations."""
    a, b = parse_key(tag)
    if not set(a + b) <= features.keys():
        return {"issue": "simulation"}
    best = None
    margin = 0.0
    for i, win in enumerate(menu.index):
        left, right = ([features[k] for k in group] for group in (a, b))
        check = robust.separation(left, right, i, sd)
        if check["margin"] > margin:
            margin = check["margin"]
            best = {
                "issue": None,
                "margin": margin,
                "test": asdict(menu.index[win]),
                "location": asdict(win),
                "higher": "left" if check["low"] > 0 else "right",
            }
    return best or {"issue": "no_separation"}


def choose(routes, method, public, models, head, replies):
    """Union the algorithmic controls with all unique interpretable requests."""
    if public["split"] != "train" or routes.keys() != head["mapping"].keys():
        raise ValueError("Training panel required")
    if not replies or replies.keys() != set(head["mapping"].values()):
        raise ValueError("Wrong reply roster")
    results = {"attempts": {}, "choices": {}}
    for qid, rows in replies.items():
        results["attempts"][qid] = [classify(row) for row in rows]
    for k, r in routes.items():
        context = selection.make_menu(r, method["tasks"][r["case"]], public)
        packet = results["attempts"][head["mapping"][k]]
        tags = set(all_pairs()) | {
            p["tag"] for p in packet if p["status"] == "distinct"
        }
        values = candidates(context, models[k])
        results["choices"][k] = {
            tag: select(context[0], values, context[2], tag) for tag in sorted(tags)
        }
    return results
