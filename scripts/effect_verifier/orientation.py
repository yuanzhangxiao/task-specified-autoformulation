"""Diagnose coordinate-dependent signs without changing any model or decision.

For a diagonal reflection S that fixes measured axes, edge i -> j picks up
S_i S_j. Thus all signs along a path cancel in pairs except at its endpoints.
The sign of a return *from* one hidden node may change. Its complete loop
polarity and the controlled contribution to the measured equation do not.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import casadi as ca
import numpy as np

from scripts.feedback_paths.audit import Profile
from scripts.mechanism_effects import measure, variations
from scripts.mechanism_effects.system import System
from scripts.mechanism_scope import admission

FLIP = {"-": "+", "+": "-"}


def reflect(profile: Profile, free: set[str]) -> Profile:
    """Transform only the graph facts used by the signed-route test."""
    if not free <= set(profile.latent):
        raise ValueError("Only hidden axes may be reflected")
    signs = {}
    for (a, b), s in profile.active.items():
        changed = (a in free) != (b in free)
        signs[a, b] = FLIP.get(s, s) if changed else s
    # Process incidence and declared domains cannot be inferred from derivatives.
    return Profile(profile.latent, profile.declared, signs, None, [])


def range_of_return(profile: Profile, free: set[str], y: str, kind: str) -> dict:
    """Exact possible status set over axis flips, linear in returned route evidence.

    This is a single predicate. Do not combine separate optima across predicates.
    """
    if (
        kind not in admission.RETURN
        or y in profile.latent
        or not free <= set(profile.latent)
    ):
        raise ValueError("Invalid signed return diagnostic")
    direct = admission.route(profile, kind, y, y)
    expected = direct["expected"]
    groups = defaultdict(set)
    fixed = open_leg = False
    for r in direct["routes"]:
        sign = r["polarity"]
        node = r["signed_part"][0]
        if sign not in FLIP:
            open_leg = True
        elif node in free:
            groups[node].add(sign)
        elif sign == expected:
            fixed = True
    unavoidable = fixed or any(len(v) == 2 for v in groups.values())
    labels = set()
    if groups or fixed:
        labels.add("consistent")
    if not unavoidable:
        labels.add("unresolved" if open_leg else "conflict")
    if direct["status"] not in labels:
        raise ValueError("Original sign was lost")
    return {
        "original": direct["status"],
        "possible": sorted(labels),
        "sensitive": len(labels) > 1,
    }


def transform(s: System, indices: set[int]) -> System:
    """Reflect a typed differential system exactly, including its preparation."""
    if s.observation is not None or not indices <= set(range(s.z)):
        raise ValueError("Expected hidden axes of a differential system")
    scale = np.ones(s.x.numel())
    for j in indices:
        scale[s.measured + j] = -1
    v = ca.SX.sym("reflected", s.x.numel())
    sign = ca.DM(scale)
    rate = sign * ca.substitute(s.rhs, s.x, sign * v)
    return replace(s, x=v, rhs=rate, start=scale[:, None] * s.start)


def check(s: System, indices: set[int], steps: int) -> dict:
    """Independently integrate all reflected equations, on the same training grids."""
    if not indices:
        raise ValueError("No hidden axis specified")
    a = variations.integrate(s, steps)
    b = variations.integrate(transform(s, indices), steps)
    metrics = ("predictions", *measure.OBSERVED, *measure.RELEASED)
    errors = {
        k: float(measure.changes(getattr(b, k), getattr(a, k)).max()) for k in metrics
    }
    if not all(np.isfinite(v) for v in errors.values()):
        raise ArithmeticError("Invalid response error")
    return {"errors": errors, "match": max(errors.values()) <= measure.MESH}
