"""Translate matched training contrasts into construction constraints and hypotheses.

The public contract is immutable. A required response is reachability, not a
specific edge. Independently disputed prohibitions run as counterfactuals.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from autoformalism.research import (
    common_construction,
    input_contrast_revision,
    required_delay_slot,
)
from autoformalism.research import specification_revision as clauses
from autoformalism.research.freeze_contract import _witness
from autoformalism.staged_topology import content_hash

POLICY = {
    "protocol": "revision-rehearsal-1",
    "point_fraction_sd": 0.01,
    "limit": 2,
    "seed": 100,
    "calls_per_start": 100,
    "recovery_rounds": 1,
    "selection": "retain all passing distinct models, rank by size then training NMSE",
    "protected": "replay all independence and current-value contradictions",
}


def _edges(contract: dict) -> dict:
    edges = {}
    for path in contract["required_paths"]:
        edges.setdefault(path["target"], []).append(path["source"])
    return edges


def _reachable(edges: dict, source: str, target: str) -> bool:
    return bool(_witness(edges, source, target, set()))


def _extend(contract: dict, pairs: list[tuple[str, str]]) -> dict:
    """Add only nonredundant demands to the constructor.

    Preserve all public mechanisms. If x must reach y and y must reach z,
    do not force a separate direct x-to-z term.
    """
    result = deepcopy(contract)
    keep = set(pairs)
    for u, y in sorted(keep):
        edges = _edges(contract)
        for x, z in keep - {(u, y)}:
            edges.setdefault(z, []).append(x)
        if _reachable(edges, u, y):
            keep.remove((u, y))
    for u, y in sorted(keep):
        key = "response_" + content_hash([u, y])[:16]
        if key in {r["id"] for r in result["requirements"]}:
            raise ValueError("Duplicate evidence identifier")
        result["requirements"].append(
            {"id": key, "text": f"Allow {u} to influence {y}."}
        )
        result["required_paths"].append(
            {"requirement_id": key, "kind": "path", "source": u, "target": y}
        )
    return result


def diagnose(contract: dict, train: list[dict]) -> dict:
    """Keep declared obligations separate from identifiable input effects."""
    errors = {
        y: POLICY["point_fraction_sd"]
        * max(1e-8, float(np.std(np.concatenate([r["targets"][y] for r in train]))))
        for y in contract["targets"]
    }
    evidence = clauses.screen(
        train, initialization=contract["initialization_mode"], errors=errors
    )
    if set(evidence) != set(contract["external_inputs"]):
        raise ValueError("Mismatched public inputs")
    reasons, required, tentative = [], [], []
    obligations, challenges = {}, []
    edges = _edges(contract)
    for u, ev in sorted(evidence.items()):
        if ev["conflict"] or ev["initialization"] not in clauses.SHARED:
            reasons.append("review preparation or data")
        obligation = "reference" if u in contract["required_inputs"] else "incomplete"
        if u in contract.get("forbidden_inputs", []):
            obligation = "incorrect"
        obligations[u] = clauses.decide(clauses.variants(u)[obligation], ev)
        for y in sorted(errors):
            # One hypothetical prohibition at a time. No true label is passed.
            excluded = {k: {y: v[y]} for k, v in ev["excluded"].items() if y in v}
            trial = clauses.decide(
                clauses.variants(u)["incorrect"], ev | {"excluded": excluded}
            )
            challenges.append({"target": y, **trial})
            if trial["judgement"] == "contradicted":
                required.append((u, y))
                if u in contract.get("forbidden_inputs", []):
                    reasons.append("contradiction with explicit prohibition")
        # For an input with no assigned endpoint, rank co-varying contrasts
        # as tentative experiments only. Never use them to mandate a path.
        if (
            u in contract["required_inputs"]
            and not ev["excluded"]
            and not any(_reachable(edges, u, y) for y in errors)
        ):
            for y, w in ev["contrasts"].get(clauses.NONE, {}).items():
                if w["other_changes"]:
                    tentative.append(
                        {
                            "driver": u,
                            "target": y,
                            "witness": w,
                            "strength": abs(w["difference"]) / errors[y],
                        }
                    )
    revised = _extend(contract, required)
    return {
        "original": contract,
        "revised": revised,
        "evidence": evidence,
        "obligations": obligations,
        "challenges": challenges,
        "required": [list(pair) for pair in required],
        "open_inputs": [
            u for u, o in obligations.items() if o["confidence"] == "unresolved"
        ],
        "suggestions": sorted(
            tentative, key=lambda x: (-x["strength"], x["driver"], x["target"])
        ),
        "blockers": sorted(set(reasons)),
    }


def conflicts(plan: dict, edges: dict) -> list[str]:
    """Check the actual graph even for paths omitted by transitive reduction."""
    reasons = [
        f"missing response {u} -> {y}"
        for u, y in plan["required"]
        if not _reachable(edges, u, y)
    ]
    original = plan["original"]
    for u in original.get("forbidden_inputs", []):
        if any(_reachable(edges, u, y) for y in original["targets"]):
            reasons.append(f"forbidden input {u}")
    return reasons


def _alternative(plan, spec, train):
    """Offer a nested extra term for one unresolved receiving equation."""
    contract = plan["revised"]
    if contract.get("balance") or contract["mode"] == "isolated":
        return None
    for hint in plan["suggestions"]:
        u, y = hint["driver"], hint["target"]
        g = spec["graph"]
        if g["variable_types"][y] != "differential" or u in g["sources"][y]:
            continue
        starts = {r["inputs"][u][0] for r in train}
        if len(starts) != 1:
            continue
        finding = {
            "status": "revise",
            "driver": u,
            "target": y,
            "baseline": starts.pop(),
        }
        names = set(
            train[0]["inputs"] | train[0]["auxiliaries"] | train[0]["covariates"]
        )
        child = input_contrast_revision.edit(
            spec, spec["formula"], finding, "direct", names
        )
        audit = common_construction.preflight(contract, child, train)
        if not audit["reasons"] and not conflicts(plan, child["graph"]["sources"]):
            return {"spec": child, "preflight": audit, "tentative": hint}
    return None


def construct(contract: dict, train: list[dict]) -> dict:
    """Construct an unchanged panel and a matched bounded revision panel."""
    plan = diagnose(contract, train)
    if contract.get("forbidden_inputs") or contract.get("mode") == "isolated":
        # Generation with a negative public role needs a distinct typed
        # inventory. This release of the experiment only strengthens paths.
        plan["blockers"].append("explicit exclusion requires restricted construction")
    if plan["blockers"]:
        return {"plan": plan, "arms": {}}
    limit = POLICY["limit"]
    original = common_construction.generate(contract, train, limit)
    revised = plan["revised"]
    pool = (
        original
        if revised == contract
        else common_construction.generate(revised, train, limit)
    )
    selected = required_delay_slot.reserve(revised, train, limit, pool)
    reserved = selected["reservation"]
    ordinary = original["shortlist"]
    shortlist = list(selected["shortlist"])
    if shortlist and reserved["selected"] is None and plan["suggestions"]:
        child = _alternative(plan, shortlist[0]["spec"], train)
        if child is not None:
            shortlist = [*shortlist[: limit - 1], child]
    arms = {"original": ordinary, "revised": shortlist}
    # A failed screen can only shrink the roster. A request for a new route
    # never authorizes bypassing another scientific obligation.
    for entries in arms.values():
        for entry in entries:
            if entry["preflight"]["reasons"]:
                raise ValueError("Unadmitted graph in roster")
    for entry in shortlist:
        if conflicts(plan, entry["spec"]["graph"]["sources"]):
            raise ValueError("Construction missed a required response")
    return {
        "plan": plan,
        "arms": arms,
        "reservation": reserved,
        "before_reservation": {
            "original": original["counts"],
            "revised": pool["counts"],
        },
    }
