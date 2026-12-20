"""Whole-graph replacement decisions from fitting observations alone."""

from __future__ import annotations

from math import isclose, isfinite

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import dynamics
from scripts.cross_response import measure
from scripts.graph_panel import forecast
from scripts.shape_response import criteria


def compare(before, after, pulse):
    """Keep a record of every retained and surrendered response comparison."""
    a, b = (
        {measure.key(p): p for p in history["changes"]} for history in (before, after)
    )
    if a.keys() != b.keys() or before["misses"].keys() != after["misses"].keys():
        raise ValueError("Contrasts or targets differ")
    lost = []
    gained = []
    for k in sorted(a):
        for check in ("resolved", "adequate"):
            if a[k][check] and not b[k][check]:
                lost.append([*k, check])
            if b[k][check] and not a[k][check]:
                gained.append([*k, check])
    reasons = []
    if after["domains"]:
        reasons.append("bound_failure")
    if not after["nmse"] < before["nmse"]:
        reasons.append("no_improvement")
    if any(n > before["misses"][k] for k, n in after["misses"].items()):
        reasons.append("more_peak_errors")
    if any(k[0] != pulse for k in lost):
        reasons.append("another_intervention")
    return {
        "before": criteria.report(before),
        "after": criteria.report(after),
        "accept": not reasons,
        "strict": not reasons and not lost,
        "gained": gained,
        "lost": lost,
        "reasons": reasons,
    }


def risk(m):
    """Compare the same training perturbation statistic in either family."""
    detail = m["optimizer"]["selection"]
    parts = {key: detail[key] for key in ("nmse", "command_change", "plateau_penalty")}
    total = detail["risk"]
    if any(not isfinite(q) or q < 0 for q in [*parts.values(), total]) or not isclose(
        total, sum(parts.values()), rel_tol=1e-8, abs_tol=1e-12
    ):
        raise ValueError("Incompatible sensitivity score")
    return {**parts, "risk": total}


def cycle(old, alternative):
    a = risk(old)
    b = risk(alternative)
    pick = b["risk"] < a["risk"]
    return {
        "accept": pick,
        "strict": pick,
        "before": a,
        "after": b,
        "reasons": [] if pick else ["no_lower_perturbation_score"],
    }


def compact(bundle, fit, rows):
    c = fit["contract"]
    choice = fit["choices"]["protected"]
    design = [inputs(r) for r in rows]
    old = []
    for e in design:
        result = forecast.one(bundle, e)
        old.append(result["attempts"][result["method"]]["predicted"])
    option = fit["trials"][choice]
    new = dynamics.simulate(option["model"], design)
    a, b = [
        criteria.stage(rows, y, c["scales"], c["driver"], c["domains"])
        for y in (old, new)
    ]
    if criteria.report(b) != {k: option["metrics"][k] for k in criteria.report(b)}:
        raise ValueError("Fitting metrics changed on replay")
    return compare(a, b, c["driver"]["driver"])
