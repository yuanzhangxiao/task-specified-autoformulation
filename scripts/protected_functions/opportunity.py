"""Determine which training-only intervention is eligible. Never use forecast errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.feedback_paths import graph
from scripts.function_revision import (
    exchange,
    field,
    geometry,
    optimize,
    policy,
    renewal,
    screen,
)
from scripts.model_discovery.inputs import Problem
from scripts.shape_screen.choice import Panel

from . import diagnosis

BROAD = ("no_shared_rate_evidence", "no_repeated_advantage")
NUMERICAL = ("unresolved_optimization", "within_refit_space")


@dataclass
class Opportunity:
    """Keep the fitting base separate from the local screen and the protected models."""

    details: dict
    anchor: dict | None = None
    protections: tuple = ()
    trace: geometry.Trace | None = None
    site: screen.Site | None = None
    evidence: dict | None = None


def _site(trace: geometry.Trace, row: dict) -> screen.Site:
    axes = row["axes"]
    levels = np.column_stack([trace.levels(a) for a in axes])
    probes = trace.project(row["target"], screen._basis(*levels.T, axes[0] == axes[1]))
    return screen.Site(
        trace, row["target"], axes, levels, trace.panel.scores(probes), probes
    )


def fixed_choice(trace, locations):
    """Probe at the unchanged parameter vector, omitting all replicas of a design."""
    hold = Panel(trace.panel.residual, trace.panel.sizes, trace.panel.refit[:, :0])
    best, score, summaries = None, None, []
    for row in locations:
        if row["distinct_gain"] <= 1e-12:
            continue
        try:
            site = _site(trace, row)
            values = hold.scores(site.probes)
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite probe scores")
        except optimize.FAILURES:
            summaries.append(
                {
                    "target": row["target"],
                    "axes": row["axes"],
                    "issue": "unstable projection",
                }
            )
            continue
        loss = float(values.mean())
        summaries.append({"target": site.target, "axes": site.axes, "fixed_mean": loss})
        if score is None or round(loss, 12) < round(score, 12):
            best, score = site, loss
    return best, summaries


def _trace(t, point):
    f = field.build(t.brief, point["model"], point["addition"])
    return geometry.trace(f, t.data, np.array(point["result"]["theta"]))


def _location(t, where: Opportunity, record: dict):
    selected = record["diagnostic"]["selected"]
    if selected:
        if "initial_gate" in record:
            winner = policy._at(record, record["incumbent"])
            refreshed = _site(_trace(t, winner), selected)
            return renewal.replacement(refreshed, float(winner["result"]["theta"][-1]))
        return _site(where.trace, selected)
    site, ranking = fixed_choice(where.trace, record["diagnostic"]["locations"])
    where.details["ranking"] = ranking
    return site


def review(problem: Problem, library: dict, record: dict | None) -> Opportunity:
    """Reuse only the authenticated training diagnostics of the original library."""
    t = problem.data
    winner = library["selected"]
    details = {
        "original": diagnosis.explain(record),
        "scope": "closed",
        "diagnostic": "inherit",
    }
    if record is None or winner is None:
        return Opportunity(details)
    gate = record["gate"]
    if gate != library["gate"]:
        raise ValueError("Different intervention gate")
    original = record["original"]
    incumbent = policy._at(record, record["incumbent"])
    anchor = policy._at(record, record["anchor"]) if "anchor" in record else original
    if anchor["addition"] or any(
        graph.restore(t.brief, p["model"]) != graph.restore(t.brief, original["model"])
        for p in (anchor, incumbent, winner)
    ):
        raise ValueError("Changed graph ancestry")
    where = Opportunity(
        details, anchor, tuple(policy._unique(original, anchor, incumbent, winner))
    )
    loss = winner["result"]["loss"]
    details.update(bound=diagnosis.audit(t, winner["model"], loss), retained_loss=loss)
    if not gate["ask"] and loss <= screen.ABS:
        return where
    if not gate["ask"] and not winner["addition"]:
        if details["bound"]["witnesses"]:
            details["diagnostic"] = "missing_route"
        elif gate["reason"] in NUMERICAL:
            details["diagnostic"] = "restart"
    if not (
        gate["ask"]
        or gate["reason"] in BROAD
        or details["diagnostic"] == "missing_route"
    ):
        return where
    try:
        where.trace = _trace(t, anchor)
    except optimize.FAILURES as exc:
        if gate["ask"]:
            raise
        details["trace_failure"] = type(exc).__name__
        return where
    if not gate["ask"] and gate["reason"] not in BROAD:
        return where
    if gate["reason"] in BROAD and not all(map(policy._stable, record["slots"])):
        raise ValueError("Broad invitation without resolved fit")
    site = where.site = _location(t, where, record)
    if site is None:
        if gate["ask"]:
            raise ValueError("Missing original invitation location")
        return where
    details["site"] = site.summary()
    if gate["ask"]:
        details["scope"] = "ordinary"
        return where
    checks = screen.compare_all(site.trace.panel.base(), site.flexible)
    where.evidence = exchange.evidence(
        problem,
        anchor,
        site,
        {"ask": True, "reason": "sensitivity_only", "checks": checks},
        library["slots"][1:],
    )
    where.evidence.update(
        invitation_scope="Exploratory only. Transferable gain is unproven.",
        original_stop=gate["reason"],
        retained_training_nmse=loss,
    )
    details["scope"] = "broader"
    return where
