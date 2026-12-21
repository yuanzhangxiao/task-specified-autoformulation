"""Matched prompt variants for proposing equation additions."""

from __future__ import annotations

import json

from scripts.curve_families import grammar, search

ARMS = ("catalog", "scores", "surface")
CATALOG = """The field available_families lists the entire existing library.
Propose three different shapes beyond it, including shapes of two arguments if
warranted. Repeating, exchanging and rescaling arguments are already tried.
A constant offset or a free overall sign or multiplier makes no new shape.
You may combine the permitted operations in new ways. Return only the three
formula strings in the required JSON object."""
SCORES = """The local_rate_evidence estimates missing effects after propagating
small changes in the selected rate through the fitted equations. The signed
scores describe one change at a time after discounting adjustable gain changes.
For one argument the three scores correspond to X, X**2, X**3. For a pair
in the listed order they correspond to X*Y, X**2*Y, X*Y**2. Here X and Y
are tanh-compressed coordinates at scale 1. A large absolute value means
a potentially useful shape. Its sign gives the direction of the gain.
These are local clues. Different shapes can agree on the same data."""
SURFACE = """The profiles estimate the missing rate as a curve and as a
joint surface using a regularized polynomial approximation. Look for how
the effect of one coordinate changes across the other. The first axis
indexes rows and the second columns in relative_rate. Values are scaled
to a maximum absolute value of 1 where sampled. A null is unknown.
The pair surface includes additive effects. On successively omitted training
events, omission_gain estimates extra error reduction from the curve over
zero, or from the pair over separate curves, divided by total residual error.
Values near or below zero give weak support. events_improved counts positive
changes. All estimates use the same fitted parent. Suggest compact alternatives
that might explain these patterns. Do not output grids or observed names."""


def extend(packet: dict, evidence: dict, arm: str) -> dict:
    """Keep the original task, marginal error summary and response schema fixed."""
    system, user = packet["messages"]
    payload = json.loads(user["content"])
    if (
        arm not in ARMS
        or system["role"] != "system"
        or user["role"] != "user"
        or packet["schema"] != grammar.SCHEMA
        or {"available_families", "local_rate_evidence"} & payload.keys()
    ):
        raise ValueError("Unexpected prompt or treatment")
    additions = [CATALOG]
    payload["available_families"] = list(search.families("wide", 0))
    if arm in ("scores", "surface"):
        seen = {k: v for k, v in evidence.items() if k != "profiles"}
        if evidence["status"] == "estimated":
            allowed = set(
                payload.get("available_arguments", payload.get("available_sources", []))
            )
            for entries in evidence["signed"].values():
                if any(not set(ids) <= allowed for ids, _ in entries):
                    raise ValueError("Unknown coordinate in scores")
            additions.append(SCORES)
            if arm == "surface":
                for grid in evidence["profiles"].values():
                    if not set(grid["arguments"]) <= allowed:
                        raise ValueError("Unknown coordinate in surface")
                seen["profiles"] = evidence["profiles"]
                additions.append(SURFACE)
        payload["local_rate_evidence"] = seen
    return {
        "schema": grammar.SCHEMA,
        "messages": [
            {"role": "system", "content": "\n".join([system["content"], *additions])},
            {
                "role": "user",
                "content": json.dumps(payload, allow_nan=False, sort_keys=True),
            },
        ],
    }
