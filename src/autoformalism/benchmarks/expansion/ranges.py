"""Largest possible values of measured quantities, and forecasts that exceed them.

Every prompt and the frozen task schema state one constraint per output: always
positive, never negative, or either sign. Neither can say that a fraction ends at one. A
forecast of 1.9 for a fraction is therefore valid under the stated constraint, although
no such fraction exists. This module declares the missing upper bounds in one place, for
every tier and every name, and counts the forecasts beyond them.

* The count is a description beside the score. It never makes a forecast invalid and
  never changes an error, because the learner was not told. Nothing is clipped.
* A bound belongs to the clean quantity. The truth and a prediction have to respect it.
  A noisy reading may lie beyond it, and a measurement is never judged by it.
* Only the meaning of a quantity gives a bound. That the percepts of A7 stay below one
  follows from the law of that system, so it is not declared here.

Convention for the end points: zero is excluded for ``positive`` and allowed for
``nonnegative`` outputs, as the prompt says. An upper bound is allowed: a fraction can
be one.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from autoformalism.benchmarks.expansion.candidates import (
    NAMINGS,
    TIERS,
    rendering,
    tier_outputs,
)
from autoformalism.benchmarks.expansion.systems import DOMAIN_WORDS, System

LOWER = {"positive": ("0", "excluded"), "nonnegative": ("0", "allowed")}


def upper_bounds(system: System, tier: str, naming: str) -> dict[str, float]:
    """Largest possible value of every bounded output, under its public name."""
    names = rendering(system, tier, naming)
    bounds = {names[k]: system.quantity(k).most for k in tier_outputs(system, tier)}
    return {k: v for k, v in bounds.items() if v is not None}


def beyond(targets: Mapping[str, np.ndarray], bounds: Mapping[str, float]) -> dict:
    """Outputs of a complete curve that exceed their bound, with how often and how far.

    A curve that was refused for its format has no targets, so nothing is counted twice.
    """
    out = {}
    for k, most in bounds.items():
        if k in targets:
            y = np.asarray(targets[k], float)
            above = int(np.sum(y > most))
            if above:
                out[k] = {"bound": most, "samples": above, "largest": float(y.max())}
    return out


def declared(system: System) -> list[dict]:
    """The range of every measured output in every tier and rendering, as table rows."""
    rows = []
    for tier in TIERS:
        if not getattr(system, tier):
            continue
        for naming in NAMINGS:
            names = rendering(system, tier, naming)
            for k in tier_outputs(system, tier):
                q = system.quantity(k)
                least, least_is = LOWER.get(q.domain, ("none", ""))
                rows.append(
                    {
                        "system": system.key,
                        "tier": tier,
                        "naming": naming,
                        "output": names[k],
                        "quantity": k,
                        "stated_in_the_prompt": DOMAIN_WORDS[q.domain],
                        "unit_in_the_prompt": "" if naming == "anonymous" else q.unit,
                        "lower_bound": least,
                        "lower_bound_is": least_is,
                        "upper_bound": "none" if q.most is None else f"{q.most:g}",
                        "upper_bound_is": "" if q.most is None else "allowed",
                    }
                )
    return rows
