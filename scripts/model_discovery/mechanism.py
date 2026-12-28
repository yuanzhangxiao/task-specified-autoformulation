"""Conditional equation-level witnesses. These findings never confer an identity."""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise

import numpy as np

from scripts.feedback_paths import graph
from scripts.flow_verifier import actors, domains

from . import interaction, witnesses


def participants(finding: dict) -> list[str]:
    """Receipt-only view for older callers. The audit recomputes all witnesses."""
    return witnesses.recorded(finding)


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
    # Complementary responses at one width can sum to an ungated source.
    # Move their shared signed magnitude to the remaining product exactly.
    for (shape, factors, w), (amount, indices) in list(terms.items()):
        if shape != "hill" or not amount:
            continue
        paired = terms.get(("inhibit", factors, w))
        if paired is None or paired[0] * amount <= 0:
            continue
        overlap = min(abs(paired[0]), abs(amount)) * (1 if amount > 0 else -1)
        terms[(shape, factors, w)][0] -= overlap
        paired[0] -= overlap
        combined = terms.setdefault(("level", factors[1:], None), [Fraction(0), []])
        combined[0] += overlap
        combined[1].extend(indices + paired[1])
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


def mechanism(
    r: actors.Realization,
    finding: dict,
    theta: list[float],
    *,
    bindings: list[dict] | None = None,
) -> dict:
    """Require material net and written effects at one jointly active context."""
    kind = finding["kind"]
    if kind not in ("gain_via", "removal_via"):
        return {"status": "out_of_scope"}
    expected = "amplification" if kind == "gain_via" else "removal"
    target = finding["target"]
    out = {
        "status": "no_direct_witness",
        "expected": expected,
        "terms": [],
        "contrasts": [],
    }
    if r.model is None or r.endpoint != "rate" or r.activity is None:
        return out
    proof = domains.certified(r)
    invariant = set(proof["invariant"]) | set(proof["inputs"])
    if bindings is None:
        bindings = witnesses.collect(r, finding)
    terms = list(contributions(r.model, theta, target))
    for item in bindings:
        path = item["path"]
        actor = item["actor"]
        if len(path) < 3 or path[-2:] != [actor, target]:
            continue
        relevant = [v for v in terms if actor in v[0].factors]
        if not relevant:
            continue
        try:
            report, masks = interaction.evaluate(
                r, path, relevant, 1 if expected == "amplification" else -1
            )
        except ArithmeticError:
            out["contrasts"].append({"path": path, "status": "numerical_failure"})
            continue
        out["contrasts"].append({"path": path, **report})
        for (f, w, g, indices), mask in zip(relevant, masks, strict=True):
            form = nature(f, actor, target, g > 0)
            names = set(f.factors)
            missing = names - invariant - r.safe
            activity = r.sample(tuple(pairwise(path)), f.factors)
            written = bool(not missing and form == expected and activity is not None)
            hits = np.flatnonzero(mask & interaction.active(r, path, names))
            qualifies = bool(written and len(hits))
            if qualifies:
                out["status"] = "conditional_witness"
            out["terms"].append(
                {
                    "path": path,
                    "actor": actor,
                    "indices": indices,
                    "signed_gain": float(g),
                    "factors": list(f.factors),
                    "shape": f.shape,
                    "width": w,
                    "form": form,
                    "vanishes_at_zero": domains.vanishes(f, target),
                    "unoriented": sorted(missing),
                    "requires_nonnegativity": sorted((names - invariant) & r.safe),
                    "common_knot": activity,
                    "written_gate": written,
                    "net_knot": int(hits[0]) if len(hits) else None,
                    "qualifies": qualifies,
                }
            )
    return out
