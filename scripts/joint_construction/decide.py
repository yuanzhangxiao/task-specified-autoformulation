"""Deliver a prediction, a scientific assessment and any separate alternative."""

from __future__ import annotations

from scripts.hypothesis_selection import policy
from scripts.hypothesis_selection.policy import Candidate


def label(candidate: Candidate | None, covered: bool) -> dict:
    """Complete applies only to the measured automatic clauses and citation audit."""
    grade = candidate.grade("protected") if candidate else "no_model"
    return {
        "key": candidate.key if candidate else "numerical_only",
        "loss": candidate.loss if candidate else None,
        "grade": grade,
        "supported": bool(covered and grade == "supported"),
    }


def select(pool: list[Candidate], covered: bool) -> dict:
    """A failed mechanism check can withhold endorsement without hiding a forecast.

    A preference for a supported candidate can raise training error by at most
    max(1e-4, .05 * min training error), measured from the best fit in the
    same numerical pool. Incomplete candidates cannot displace the numerical
    reference because of their relative number of missing requirements.
    """
    ranking = policy.choose(pool, "original")
    rows = {c.key: c for c in pool}
    reference = rows.get(ranking["key"])
    frontier = policy.portfolio(pool)
    supported = [rows[k] for k in frontier["supported"]] if covered else []
    shared = [c for c in supported if c.key in ranking["band"]]
    winner = min(shared, key=Candidate.simplicity) if shared else reference
    alternative = None
    if supported:
        alternative = (
            winner if shared else min(policy.band(supported), key=Candidate.simplicity)
        )
    close = [k for k in ranking["band"] if k in frontier["supported"]]
    return {
        "reference": label(reference, covered),
        "primary": label(winner, covered),
        "scientific": label(alternative, covered) if alternative else None,
        "decision": (
            "interpretation_gap"
            if not covered
            else "supported_in_band"
            if shared
            else "supported_outside_band"
            if alternative
            else "no_supported_fit"
        ),
        "checklist_in_band": close,
        "qualified": sorted(rows),
        "band": ranking["band"],
        **frontier,
    }


def groups(
    rosters: dict[str, list[str]], models: dict[str, Candidate], covered: bool
) -> dict:
    """Separate additional construction from extra fitted parameter vectors."""
    names = {key for roster in rosters.values() for key in roster}
    if (
        set(rosters) != {"H", "J"}
        or len(names) != sum(map(len, rosters.values()))
        or names.intersection({"numerical_only", "parent"})
        or any("+" in n for n in names)
        or models.keys() - (names | {"parent"} | {f"{n}+" for n in names})
        or any(k != c.key for k, c in models.items())
    ):
        raise ValueError("Mismatched candidate rosters")
    out = {}
    for group in ("H", "J", "HJ"):
        slots = [n for arm in group for n in rosters[arm]]
        for again in (False, True):
            keys = ["parent", *slots]
            if again:
                keys.extend(f"{n}+" for n in slots)
            pool = [models[k] for k in keys if k in models]
            out[group + ("+" if again else "")] = select(pool, covered)
    return out
