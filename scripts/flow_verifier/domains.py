"""A sufficient invariant-region proof from the written vector field.

Coordinates constrained only by an initial value of zero are not declared
stocks. They can nevertheless have a provable lower bound. The result holds
during existence of a solution, with the stated input and start assumptions.
"""

from __future__ import annotations

from dataclasses import replace

from scripts.feedback_paths.graph import Flow

from .actors import Realization


def vanishes(flow: Flow, face: str) -> bool:
    """All admitted transforms vanish at zero except the inhibiting factor."""
    return face in flow.factors[1:] or (
        bool(flow.factors) and flow.factors[0] == face and flow.shape != "inhibit"
    )


def certified(r: Realization) -> dict:
    """Return the greatest simultaneous sign certificate found by termwise tests."""
    if r.model is None or r.endpoint != "rate":
        return {"available": False}
    states = set(r.outputs) | set(r.profile.latent)
    ports = set(r.safe) - states
    zero = {a for a, k in zip(r.model.z, r.model.hidden, strict=True) if k == "zero"}
    initial = (states & r.safe) | zero
    kept = set(initial)
    removed = {}
    terms = {a: [] for a in initial}
    for i, (f, g) in enumerate(zip(r.model.flows, r.gains, strict=True)):
        if not g:
            continue
        for effect in f.effects:
            name = effect[1:]
            if name not in initial or vanishes(f, name):
                continue
            inward = (g > 0) == effect.startswith("+")
            # A positive transform of an unsigned argument is sufficient.
            # A sine is never signed on the entire nonnegative ray.
            if f.shape == "sin" or not inward:
                terms[name].append((i, None))
            else:
                indices = 1 if f.shape in ("hill", "inhibit") else 0
                terms[name].append((i, set(f.factors[indices:])))
    while kept:
        block = {}
        for name in sorted(kept):
            missing = [
                i for i, deps in terms[name] if deps is None or not deps <= ports | kept
            ]
            if missing:
                block[name] = missing
        if not block:
            break
        kept.difference_update(block)
        removed.update(block)
    return {
        "available": True,
        "inputs": sorted(ports),
        "eligible": sorted(initial),
        "invariant": sorted(kept),
        "from_zero": sorted(kept & zero),
        "unproved_terms": removed,
    }


def for_transfer(r: Realization, proof: dict) -> Realization:
    """Extend the material test only to boundary-certified zero starts.

    A mathematical bound is not a physical label or a new orientation for a
    free signed state. Keep measurements and signed path evidence unchanged.
    """
    if not proof["available"] or r.activity is None:
        return r
    add = {k for k in proof["from_zero"] if min(r.activity.points[k]) >= 0}
    return replace(r, safe=r.safe | add)
