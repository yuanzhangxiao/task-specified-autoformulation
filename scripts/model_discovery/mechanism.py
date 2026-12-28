"""Conditional equation-level witnesses. These findings never confer an identity."""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise

from scripts.feedback_paths import graph
from scripts.flow_verifier import actors, domains


def participants(finding: dict) -> list[str]:
    """Only a positive, established witness can nominate a particular coordinate."""
    if finding["status"] != "consistent" or finding["role"] != "required":
        return []
    e = finding.get("evidence", {})
    who = e.get("witness", {}).get("actor", e.get("actor"))
    if who:
        return [who]
    if finding["kind"] == "exclusive_production":
        paths = [
            v["path"][:-1] for r in e.get("entries", []) for v in r.get("routes", [])
        ]
        return sorted(set.intersection(*(set(v) for v in paths))) if paths else []
    if finding["kind"] == "opposing_recovery":
        refined = [v["actor"] for v in finding.get("refinement", []) if v["pass"]]
        return sorted(set(e.get("actors", [])) | set(refined))
    return []


def contributions(model: graph.Model, theta: list[float], target: str):
    """Combine identical fitted terms in this equation, including opposite signs."""
    width = len(model.flows)
    terms = {}
    for i, f in enumerate(model.flows):
        w = None
        if f.shape != "level":
            w = theta[width]
            if not w > 0:
                raise ValueError("Expected a positive response width")
            width += 1
        for effect in f.effects:
            if effect[1:] != target:
                continue
            key = (f.shape, f.canonical({}).factors, w)
            q = terms.setdefault(key, [Fraction(0), []])
            q[0] += Fraction(theta[i]) * (1 if effect[0] == "+" else -1)
            q[1].append(i)
    for (shape, factors, w), (value, indices) in terms.items():
        if value:
            yield graph.Flow(("+" + target,), shape, factors), w, value, indices


def nature(f: graph.Flow, actor: str, target: str, positive: bool) -> str:
    """Classify a written contribution on the strictly positive orthant."""
    inhibitory = f.shape == "inhibit" and f.factors[0] == actor
    if f.shape == "sin" or (inhibitory and f.factors.count(actor) > 1):
        return "sign_unknown"
    gated = domains.vanishes(f, target)
    if inhibitory:
        return "suppressed_source" if positive else "suppressed_loss"
    if positive:
        return "amplification" if gated else "source_without_gate"
    return "removal" if gated else "loss_without_gate"


def mechanism(r: actors.Realization, finding: dict, theta: list[float]) -> dict:
    """Require a matching term, participant, domain and joint active path."""
    kind = finding["kind"]
    if kind not in ("gain_via", "removal_via"):
        return {"status": "out_of_scope"}
    expected = "amplification" if kind == "gain_via" else "removal"
    target = finding["target"]
    out = {"status": "no_direct_witness", "expected": expected, "terms": []}
    if r.model is None or r.endpoint != "rate":
        return out
    who = participants(finding)
    path = finding.get("evidence", {}).get("witness", {}).get("path", [])
    if len(who) != 1 or len(path) < 3 or path[-2:] != [who[0], target]:
        return out
    actor = who[0]
    out["actor"] = actor
    proof = domains.certified(r)
    invariant = set(proof["invariant"]) | set(proof["inputs"])
    for f, w, g, indices in contributions(r.model, theta, target):
        if actor not in f.factors:
            continue
        form = nature(f, actor, target, g > 0)
        names = set(f.factors)
        missing = names - invariant - r.safe
        active = r.sample(tuple(pairwise(path)), f.factors)
        qualifies = bool(not missing and form == expected and active is not None)
        if qualifies:
            out["status"] = "conditional_witness"
        out["terms"].append(
            {
                "indices": indices,
                "signed_gain": float(g),
                "factors": list(f.factors),
                "shape": f.shape,
                "width": w,
                "form": form,
                "vanishes_at_zero": domains.vanishes(f, target),
                "unoriented": sorted(missing),
                "requires_nonnegativity": sorted((names - invariant) & r.safe),
                "common_knot": active,
                "qualifies": qualifies,
            }
        )
    return out
