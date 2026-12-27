"""Post-selection sensitivity checks for named roles and unoriented coordinates.

These questions never choose a model. Each certificate refers to one explicit
ODE graph, not the identifiability of a particular physical substance.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

from scripts.effect_verifier import language, orientation
from scripts.feedback_paths import audit, graph
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_selection import evidence
from scripts.mechanism_scope import admission

from . import requirements

SCOPE = "eaf1f0361a9a0a2c6146b37af41362d1e2bc0dd275be72bdf35405d678a82c18"


def supplied(folder: Path) -> dict:
    """Authenticate separately supplied scopes without changing the base program."""
    tasks = requirements.supplied(folder)
    path = folder / "scope" / "scope.json"
    if ids.sha(path) != SCOPE:
        raise ValueError("Unknown role annotations")
    obj = json.loads(path.read_bytes())
    contexts = obj["tasks"]
    if (
        obj["sources"]["roster.json"] != requirements.ROSTER
        or contexts.keys() != tasks.keys()
        or ids.sha(path.parent / "PLAN.md") != obj["plan_sha256"]
    ):
        raise ValueError("Wrong role panel")
    for key, t in tasks.items():
        ctx = contexts[key]
        if (
            ctx["aliases"] != t["aliases"]
            or ctx["bullets"].keys() != t["bullets"].keys()
        ):
            raise ValueError("Role panel does not match its contract")
        for line, r in ctx["bullets"].items():
            b = t["bullets"][line]
            if r["statement"] != b["statement"] or set(r["atoms"]) != {
                it["property"]
                for it in b["answer"]["items"]
                if it["role"] != "optional"
            }:
                raise ValueError("Unbound role")
    return contexts


def profile(entity: dict) -> audit.Profile:
    p = entity["graph"]
    return audit.Profile(
        tuple(p["latent"]),
        {tuple(e) for e in p["edges"]},
        {(x, y): s for x, y, s in p["active"]},
        None,
        [],
    )


def chain(p: audit.Profile, nodes: list[str], signs: list[str | None]) -> dict:
    """Require one simple path or cycle containing every named node in order.

    A prescribed leg can contain other states. An unprescribed sign needs only
    activity. A mixed or inactive required leg cannot certify a signed witness.
    """
    loop = nodes and nodes[0] == nodes[-1]
    unique = nodes[:-1] if loop else nodes
    if (
        len(nodes) < 3
        or len(unique) != len(set(unique))
        or len(signs) + 1 != len(nodes)
        or not set(signs) <= {"+", "-", None}
    ):
        raise ValueError("Invalid ordered path or cycle")
    uncertain = False
    count = 0
    for path in graph.paths(p.declared, nodes[0], nodes[-1]):
        # Endpoints are fixed. In a cycle the final occurrence is the return.
        if not set(nodes[1:-1]) <= set(path[1:-1]):
            continue
        loc = [0, *(path.index(v) for v in nodes[1:-1]), len(path) - 1]
        if loc != sorted(loc):
            continue
        count += 1
        parts = [evidence.polarity(p, path[a : b + 1]) for a, b in pairwise(loc)]
        pairs = list(zip(parts, signs, strict=True))
        if any(q in {"+", "-"} and expected and q != expected for q, expected in pairs):
            continue
        if any(q == "inactive" or (expected and q == "mixed") for q, expected in pairs):
            uncertain = True
            continue
        return {"status": "consistent", "path": list(path), "signs": parts}
    return {
        "status": "unresolved" if uncertain else "conflict",
        "reason": "no_shared_path" if count == 0 else "no_compatible_active_signs",
    }


def role_audit(model: dict, ctx: dict) -> dict:
    """Test role ordering and flag conclusions that depend on a coordinate choice."""
    p = profile(model)
    signed = set(model["signed"] or ())
    changes = []
    for a in model["cases"]["effects"]["checks"][1:]:
        code = language.Atom(a["source"], a["target"], a["kind"]).code()
        scope = ctx["bullets"][a["citation"]]["atoms"][code]
        item = {"claim": code, "line": a["citation"], "base": a["status"]}
        if a["kind"] in admission.RETURN and signed:
            alt = orientation.range_of_return(p, signed, a["target"], a["kind"])
            if alt["sensitive"]:
                changes.append(
                    item | {"reason": "axis_sign", "alternatives": alt["possible"]}
                )
        if scope["scope"] == "measured":
            changes.append(
                item | {"reason": "requires_measured_actor", "roles": scope["measured"]}
            )
    bindings = {}
    for line, b in ctx["bullets"].items():
        if b["chain_status"] != "required":
            continue
        path = b["chain"]
        if model["observation"] != "rate":
            bindings[line] = {"status": "unresolved", "reason": "observation_map"}
        else:
            bindings[line] = chain(p, path["nodes"], path["leg_signs"])
    return {"scope_flags": changes, "paths": bindings}
