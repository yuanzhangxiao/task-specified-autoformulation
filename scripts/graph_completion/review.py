"""Qualification on completed equations. A structural opening is only a start."""

from __future__ import annotations

from dataclasses import replace
from math import fsum

import numpy as np

from scripts.function_revision import optimize
from scripts.graph_release import locks
from scripts.information_revision import admission, resolution
from scripts.information_revision.intervals import Intervals
from scripts.information_revision.waveforms import Responses
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup, menu, solver
from scripts.robust_transfer.surgery import Seed

from .offers import CONTINUE, CONTROL, Offer
from .trace import Diagnosis, diagnose


def point(p: Problem, offer: Offer, raw: dict, slot: str):
    """Never reclassify a failed mesh, sign or domain as a scientific success."""
    seed = replace(offer.seed, theta=raw["theta"])
    path = resolution.refine(p.data, seed, raw)
    result = path[-1]
    receipt = {
        "slot": slot,
        "source": offer.kind,
        "model": seed.model,
        "addition": None,
        "result": result,
        "refinements": len(path) - 1,
    }
    if result["issues"]:
        return receipt | {"rejected": result["issues"]}
    try:
        verdict = resolution.review(p, seed, result)
    except optimize.FAILURES as exc:
        return receipt | {"rejected": ["unresolved_" + type(exc).__name__]}
    return receipt | {"review": verdict, "rejected": []}


def signal(ev: Intervals, d: Diagnosis, v: dict) -> dict:
    """Score contrasts on the actually blocked knots and whole measured prefixes."""
    t = ev.t
    x = resolution.values(t, Seed.parent(v), v["result"].get("factor", 1))
    whole = Responses(ev, ev.pairs).summary(x) if ev.pairs else None
    gaps = []
    offsets = np.r_[0, np.cumsum(t.data.mesh.batch.sizes)]
    for g in d.gaps:
        left, right = (offsets[i] + np.array(g.indices) - 1 for i in (g.a, g.b))
        j = t.brief.y.index(g.target)
        scale = t.data.mesh.weight[j]

        def diff(a, left=left, right=right, j=j, scale=scale):
            return (a[j, left] - a[j, right]) * scale

        actual, pred = diff(t.data.reference), diff(x)
        k = int(np.argmax(abs(actual)))
        gaps.append(
            {
                "left": g.a,
                "right": g.b,
                "target": g.target,
                "sources": g.sources,
                "count": len(g.indices),
                "k": g.indices[k],
                "peak": float(actual[k]),
                "at_peak": float(pred[k]),
                "visible": bool(
                    max(abs(pred)) > 2 * ev.radius[g.target] / ev.scales[g.target]
                ),
                "direction": bool(pred[k] * actual[k] > 0),
                "energy": float(np.mean(actual**2)),
                "mse": float(np.mean((actual - pred) ** 2)),
            }
        )
    return locks.plain(
        {
            "whole": whole,
            "gaps": gaps,
            "focus_mse": fsum(v["mse"] for v in gaps) / max(1, len(gaps)),
            "null_mse": fsum(v["energy"] for v in gaps) / max(1, len(gaps)),
        }
    )


def changes(old: dict, new: dict) -> list[str]:
    """An aggregate gain cannot redeem a still silent intervention."""
    issues = []
    if not new["gaps"] or not all(g["visible"] for g in new["gaps"]):
        issues.append("silent_on_obstructed_samples")
    if not new["focus_mse"] < min(old["focus_mse"], new["null_mse"]):
        issues.append("no_focal_energy_gain")
    a, b = old["whole"], new["whole"]
    if a and b:
        if b["mean_sq_error"] > a["mean_sq_error"] + 1e-12:
            issues.append("worse_overall_contrasts")
        for before, after in zip(a["pairs"], b["pairs"], strict=True):
            if (
                before["same_direction"]
                and before["energy_recovered"] > 0.0
                and not after["same_direction"]
            ):
                issues.append("lost_successful_direction")
                break
    return issues


def remove(t, diagnosis: Diagnosis, v: dict, offer: Offer):
    """Delete a registered block, never refit. Disconnected auxiliaries are allowed.

    For a rebuild the nested ablation removes all rate terms directly driven
    by any challenged external origin. It is a joint information test only.
    """
    if offer.kind == CONTINUE:
        indices = offer.seed.link["indices"]
        scope = "new_readouts"
    else:
        origins = set().union(*(set(g.sources) for g in diagnosis.gaps))
        indices = [
            i
            for i, f in enumerate(offer.seed.model["flows"])
            if origins.intersection(f["factors"])
        ]
        scope = "challenged_driver_block"
    r = v["result"]
    theta = np.array(r["theta"])
    theta[indices] = 0.0
    trial = resolution.simulate(
        t, replace(offer.seed, theta=theta.tolist()), r.get("factor", 1)
    )
    change = trial["loss"] - r["loss"] if "loss" in trial else None
    return {
        "indices": indices,
        "scope": scope,
        "issues": trial["issues"],
        "loss_change": change,
        "status": "inconclusive"
        if change is None
        else ("contributes" if indices and change > 1e-12 else "no_gain"),
    }


def audit(
    p: Problem,
    ev: Intervals,
    d: Diagnosis,
    prior: dict,
    old: dict,
    v: dict,
    offer: Offer,
):
    """Use only the full training set for final protection against its incumbent."""
    if v["rejected"] or offer.kind == CONTROL:
        raise ValueError("No complete challenger")
    reasons = []
    evidence = {"guards": []}
    try:
        f = diagnose(ev, v["model"])
        if f.gaps:
            reasons.append("still_obstructed")
        anchors = [prior]
        if (factor := v["result"].get("factor", 1)) > 1:
            anchors.append(admission._fine_prior(p, prior, factor))
        for a in anchors:
            review = admission.external(p, ev, offer.seed, v, a, main=True)
            evidence["guards"].append(review)
            reasons.extend(review["lost"])
        if solver.guard(prior, v, link=True, reduced=False):
            reasons.append("insufficient_link_gain")
        response = signal(ev, d, v)
        evidence["response"] = response
        reasons.extend(changes(old, response))
        erase = remove(p.data, d, v, offer)
        evidence["removal"] = erase
        if erase["status"] != "contributes":
            reasons.append("removal_" + erase["status"])
    except optimize.FAILURES as exc:
        reasons.append("unresolved_" + type(exc).__name__)
    return locks.plain(
        evidence | {"reasons": sorted(set(reasons)), "admissible": not reasons}
    )


def package(p: Problem, original: dict, winner: dict | None):
    """Keep a fully approved incumbent service untouched on abstention."""
    if not winner:
        return original
    if not winner.get("admissible") or winner["rejected"]:
        raise ValueError("Attempted promotion of an unapproved repair")
    # Existing alternates must respect any additional binding successes. Do not
    # promote the old primary to the reserve or change its former precedence.
    options = [
        v
        for v in original["alternatives"]
        if v["id"].startswith("invariant-") or backup.protects(winner, v["value"])
    ]
    route = locks.plain(
        {
            "mode": "combined",
            "primary": backup.name(winner),
            "selected": winner,
            "supported": menu.supported(p, winner),
            "alternatives": options,
        }
    )
    backup.verify(route)
    return route
