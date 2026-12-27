"""Matched evaluation of a forecast, a scientific choice, and unresolved hypotheses."""

from __future__ import annotations

from scripts.effect_verifier import checks, comparison, library, pipeline
from scripts.feedback_paths.public import Brief
from scripts.graph_release import locks
from scripts.hypothesis_selection import policy

from .requirements import formal_only

MODES = ("formal", *checks.POLICIES)


def recommend(pool: list[policy.Candidate], covered: bool) -> dict:
    """Offer a protected prediction and a separate conflict-free scientific priority.

    The latter is provisional if even one binding test remains undecided.
    The two policies must agree on the *existence* of a supported fit.
    """
    current = pipeline.select(pool, covered)
    alt = comparison.no_conflict(pool, covered)
    chosen = alt["choice"]
    if bool(current["scientific"]) != bool(chosen and chosen["supported"]):
        raise ValueError("Scientific feasibility mismatch")
    if not covered:
        status = "interpretation_gap"
    elif not pool:
        status = "no_fit"
    elif chosen is None:
        status = "all_conflict"
    else:
        status = "supported" if chosen["supported"] else "provisional"
    if pool:
        best = min(c.loss for c in pool)
        if current["primary"]["loss"] > best + max(1e-4, 0.05 * best):
            raise ValueError("Forecast outside the registered band")
    return {**current, "scientific_first": alt | {"status": status}}


def all_modes(
    b: Brief, scope: dict, model: checks.Model, key: str, loss: float, cost: tuple
):
    """The same fitted vector, response measurements and reader in every ablation."""
    yield "formal", pipeline.grade(b, formal_only(b), model, key, loss, cost, "routes")
    for mode in checks.POLICIES:
        yield mode, pipeline.grade(b, scope, model, key, loss, cost, mode)


def verdict(c: policy.Candidate, optional: list) -> dict:
    return {
        "grade": c.grade("protected"),
        "penalties": list(c.penalties("protected")),
        "checks": c.findings,
        "optional": optional,
        "pattern": c.pattern,
    }


def record(
    b: Brief, scope: dict, m: checks.Model, key: str, loss: float, cost: tuple
) -> dict:
    cases = {
        name: verdict(c, opts)
        for name, (c, opts) in all_modes(b, scope, m, key, loss, cost)
    }
    return locks.plain(
        {
            "loss": loss,
            "cost": cost,
            "cases": cases,
            "witness": library.witness(m),
            "graph": library.identity(m.profile),
            "observation": m.effects["endpoint"],
            "signed": [
                z for z, v in zip(m.flow.z, m.flow.hidden, strict=True) if v == "signed"
            ]
            if m.flow
            else None,
        }
    )


def candidate(name: str, row: dict, mode: str) -> policy.Candidate:
    entry = row["cases"][mode]
    c = policy.Candidate(
        name,
        row["loss"],
        tuple(row["cost"]),
        entry["pattern"],
        tuple(entry["checks"]),
        (),
    )
    if entry["grade"] != c.grade("protected") or entry["penalties"] != list(
        c.penalties("protected")
    ):
        raise ValueError("Inconsistent model receipt")
    return c


def decide(b: Brief, scope: dict, models: dict, slots: list[str]) -> dict:
    """Report executable properties and whole mechanism coverage independently."""
    hard, _, complete = pipeline.bind(scope, b)
    policies = {}
    if len(set(slots)) != len(slots) or set(slots) - models.keys():
        raise ValueError("Unknown or repeated model")
    for mode in MODES:
        pool = [candidate(k, models[k], mode) for k in slots]
        covered = bool(hard and not scope["issues"])
        if mode == "formal":
            policies[mode] = {"declared": recommend(pool, True)}
        else:
            known = recommend(pool, covered)
            policies[mode] = {
                "declared": known,
                "complete": known if complete else recommend(pool, False),
            }
    return locks.plain(policies)


def probes(scope: dict, b: Brief) -> set:
    obligation, extras, _ = pipeline.bind(scope, b)
    return {a for a, _, _ in obligation} | set(extras)
