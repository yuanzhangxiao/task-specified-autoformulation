"""Training-only replay of fixed temperature edits and unchanged-equation controls."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from autoformalism.research import (
    candidate_fitting as fit,
)
from autoformalism.research import (
    fit_information,
    fit_recovery_search,
    memory_profile,
)
from autoformalism.research import (
    fit_protection as guard,
)
from autoformalism.research import (
    fit_recovery_stopping as stopping,
)
from autoformalism.research.memory_protection import DualSearch
from autoformalism.staged_topology import content_hash

PROTOCOL = "temperature-memory-recovery-1"
STEPS = 4
BUDGET = 800
POINT_BUDGET = 3 * BUDGET


def engine(data: dict, arm: str) -> fit._Engine:
    """Recompile identical registered equations on the common training grid."""
    original = data[arm]
    e = fit._Engine(
        data["contract"],
        data[arm + "_spec"],
        data["train"],
        original["support"],
        original["seed"],
    )
    e.set_resolution(STEPS)
    return e


def evidence(curves: list, points: list) -> list:
    """Keep signed errors and overshoot tests at the original times."""
    by_id = {c["trajectory_id"]: c for c in curves}
    result = []
    for p in points:
        row = by_id[p["trajectory_id"]]
        i = p["index"]
        obs = row["observed"]["T"]
        if row["time"][i] != p["time"] or obs[i] != p["observed"]:
            raise ValueError("Changed reference point")
        pred = row["predicted"]["T"][i]
        result.append(
            {
                "event": p["trajectory_id"],
                "time": p["time"],
                "observed": obs[i],
                "predicted": pred,
                "error": pred - obs[i],
                "floor": p["floor"],
                "within": abs(pred - obs[i]) <= p["floor"],
                "observed_above_initial": obs[i] - obs[0],
                "predicted_above_initial": pred - obs[0],
            }
        )
    return result


def replay(e: fit._Engine, params: dict, points: list) -> dict:
    """Independent public replay with a fresh integrator at twice the resolution."""
    out = e.replay({"parameters": params})
    if out is None:
        raise ValueError("Unqualified temperature replay")
    fitted, panel = out
    curves = panel["curves"]
    return {
        "report": fit._describe(e, fitted, panel),
        "curves": curves,
        "point_mse": fit._point_error(curves, points, e.scales),
        "points": evidence(curves, points),
        "training_nmse": panel["nmse"],
    }


def _lost(references: dict, candidate: dict) -> dict:
    return {name: guard.violations(ref, candidate) for name, ref in references.items()}


def _score(e: fit._Engine, predictions: np.ndarray, search: DualSearch | None) -> float:
    if search is None:
        return stopping.score(e, predictions)
    error = (predictions - e.obs) / e.scale[:, None]
    return float(np.mean(search.residual(error[..., None]) ** 2))


def _attempt(e, stage, i, seed, shot, refs, points, search):
    a = shot | {"stage": stage, "start": i, "seed_hash": content_hash(seed)}
    params = shot["parameters"]
    if params is None:
        return a
    a.update(replay(e, params, points))
    y = np.concatenate([y for y, _ in e.model.run(e.records, e.vector(params))], axis=1)
    a["loss"] = _score(e, stopping.matrix(e, a["curves"]), search)
    a["coarse_loss"] = _score(e, y, search)
    a["lost"] = _lost(refs, a["report"])
    a["violations"] = [f"{k}/{v}" for k, vs in a["lost"].items() for v in vs]
    return a


def _summarize(e: fit._Engine, stage: str, attempts: list, pairs: list) -> dict:
    check = stopping.assess(e, attempts, pairs, stage)
    # A pooled optimum can be numerically reproducible while breaking parent limits.
    eligible = [
        a
        for a in attempts
        if "report" in a
        and not a["report"]["reasons"]
        and (stage in ("pooled", "profile") or not a["violations"])
    ]
    best = min(eligible, key=lambda a: (a["loss"], a["start"]), default=None)
    return {
        "check": check,
        "attempts": attempts,
        "selected": best["start"] if best else None,
        "calls": sum(a["calls"] for a in attempts),
        "information": fit_information.assess(e, best["parameters"]) if best else None,
    }


def selected(record: dict) -> dict:
    if record["selected"] is None:
        raise ValueError("No eligible checkpoint")
    return record["attempts"][record["selected"]]


def decision(parent: dict, stages: dict) -> dict:
    """The point-only challenge is diagnostic. It cannot approve a replacement."""
    p = stages["protected"]
    reasons = []
    for name in ("pooled", "profile", "protected"):
        if not stages[name]["check"]["numerical_agreement"]:
            reasons.append(name + "_unsettled")
    if any(
        stages[name]["selected"] is None for name in ("pooled", "profile")
    ) or not stopping.close(
        selected(stages["pooled"])["loss"], selected(stages["profile"])["loss"]
    ):
        reasons.append("pooled_crosscheck_unconfirmed")
    if not p["check"]["preserved"]:
        reasons.append("protection_unconfirmed")
    if p["selected"] is None:
        reasons.append("no_eligible_protected_fit")
    else:
        if p["information"]["status"] == "unresolved":
            reasons.append("sensitivity_unresolved")
        if any(
            a.get("point_mse", np.inf) >= 0.9 * parent["point_mse"]
            for a in p["attempts"]
        ):
            reasons.append("insufficient_point_improvement")
        if any(not pt["within"] for a in p["attempts"] for pt in a.get("points", [])):
            reasons.append("original_point_outside_floor")
    if any(a["stop"] == "rate_boundary" for a in stages["profile"]["attempts"]):
        reasons.append("pooled_rate_boundary")
    return {"eligible": not reasons, "reasons": reasons}


def run(data: dict, arm: str, save: Callable) -> dict:
    """Compare both starts at every stage without selecting across objectives."""
    if arm not in ("control", "child"):
        raise ValueError("Unknown temperature arm")
    e = engine(data, arm)
    points = data["points"]
    parent = replay(engine(data, "parent"), data["parent"]["fit"]["parameters"], points)
    if parent["curves"] != data["parent"]["curves"]:
        raise ValueError("Parent replay changed")
    embedding = (
        data["embedding"] if arm == "child" else data["parent"]["fit"]["parameters"]
    )
    base = replay(e, embedding, points)
    if base["curves"] != parent["curves"] or guard.violations(
        parent["report"], base["report"]
    ):
        raise ValueError("Parent embedding changed forecasts or protections")
    saved = sorted(
        (a for a in data[arm]["attempts"] if a["stage"] == "pooled"),
        key=lambda a: a["start"],
    )
    seeds = [a["parameters"] for a in saved]
    refs = {"parent": parent["report"], "archived": min(saved, key=fit._rank)["report"]}
    pairs = refs["parent"]["contrasts"]["pairs"]
    stages = {}

    def compare(stage, starts, solve, search=None):
        group = []
        for i, seed in enumerate(starts):
            shot = save(
                f"{stage}-{i}", [seed, refs, points], lambda seed=seed: solve(seed)
            )
            group.append(_attempt(e, stage, i, seed, shot, refs, points, search))
        stages[stage] = _summarize(e, stage, group, pairs)

    compare("pooled", seeds, lambda s: fit_recovery_search.recover(e, s, budget=BUDGET))
    compare("profile", seeds, lambda s: memory_profile.profile(e, s, budget=BUDGET))
    refs["continued"] = selected(stages["pooled"])["report"]
    embedded_losses = _lost(refs, base["report"])

    def protect(stress):
        return DualSearch(
            e,
            refs["parent"],
            refs["continued"],
            points,
            POINT_BUDGET if stress else BUDGET,
            prior=refs["archived"],
            points_only=stress,
        )

    search = protect(False)
    compare(
        "protected",
        [a["parameters"] for a in stages["pooled"]["attempts"]],
        search.run,
        search,
    )
    if stages["protected"]["selected"] is not None:
        stress = protect(True)
        compare(
            "points_only",
            [selected(stages["protected"])["parameters"], embedding],
            stress.run,
            stress,
        )
    return {
        "protocol": PROTOCOL,
        "training_only": True,
        "arm": arm,
        "data": data["identity"],
        "parent": parent,
        "embedding": {
            "parameters": embedding,
            "max_gap_K": 0.0,
            "lost": embedded_losses,
        },
        "limits": {k: guard.limits(r) for k, r in refs.items()},
        "stages": stages,
        "decision": decision(parent, stages),
    }
