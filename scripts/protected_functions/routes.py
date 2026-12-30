"""Paired numerical restarts and explicit dependency edits. No language input."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.function_revision import audit, competition, field, optimize, trials
from scripts.graph_release.locks import plain
from scripts.joint_fitting import recovery

from . import diagnosis, directions
from .opportunity import Opportunity


def _marks(base, theta, drop):
    """The old amplitudes, widths and common starts follow their original roles."""
    keep = [j for j in range(len(base.model.flows)) if j != drop]
    gains = [theta[j] for j in keep] + [0.0]
    widths = [theta[base.widths[j]] for j in keep if j in base.widths]
    starts = [theta[base.initials[j]] for j in sorted(base.initials)]
    return gains + widths + starts


def _edit(t, trace, theta, candidate, receiver, source, observed):
    base = trace.field
    flows = base.model.flows
    drops = [None]
    if len(flows) == graph.MAX_FLOWS:
        sensitivity = np.linalg.norm(trace.panel.refit[:, : len(flows)], axis=0)
        drops = sorted(range(len(flows)), key=lambda i: abs(theta[i]) * sensitivity[i])
    for drop in drops:
        kept = tuple(f for i, f in enumerate(flows) if i != drop)
        model = graph.Model(base.model.hidden, (*kept, candidate))
        try:
            model.validate(t.brief)
        except ValueError:
            continue
        if receiver not in diagnosis.ancestors(model.edges, observed):
            continue
        point = _marks(base, theta, drop)
        f = integrate.Field.build(t.brief, model)
        low, high = field.bounds(f, t.data, False)
        if len(point) != f.count or (point < low).any() or (point > high).any():
            continue
        return {
            "source": source,
            "target": observed,
            "receiver": receiver,
            "model": plain(asdict(model)),
            "theta": point,
            "drop": drop,
            "gain_index": len(kept),
            "key": model.key,
        }
    return None


def _offers(t, where: Opportunity, witness: dict):
    trace = where.trace
    anchor = where.anchor
    src, target = witness["source"], witness["target"]
    states = trace.field.states
    scope = diagnosis.ancestors(trace.field.model.edges, target)
    if src in scope:
        raise ValueError("The proposed driver is already a declared ancestor")
    active = {
        (e["source"], e["target"]) for e in anchor["result"]["edges"] if e["active"]
    }
    for receiver in states:
        if receiver not in scope:
            continue
        names = [v for v in states + trace.field.supplied if (v, receiver) in active]
        for partner in [None, *names]:
            factors = (src, partner) if partner else (src,)
            new = graph.Flow(("+" + receiver,), "level", factors, True)
            term = _edit(
                t, trace, anchor["result"]["theta"], new, receiver, src, target
            )
            if term is None:
                continue
            values = trace.coords[src]
            if partner:
                values = values * trace.coords[partner]
            if not np.isfinite(values).all() or np.max(np.abs(values)) <= 1e-10:
                continue
            try:
                y = trace.project(receiver, values[:, None])
                gain = directions.single_gain(trace.panel, y)
                loss = float(np.mean(gain))
            except optimize.FAILURES:
                continue
            if np.isfinite(loss) and np.linalg.norm(y) > 1e-10:
                yield term | {"factors": list(factors), "mean": loss}


def shortlist(t, where: Opportunity):
    """Most consequential witness first. At most one slot for a canonical graph."""
    result = []
    seen = set()
    if where.trace is None:
        return result
    for item in where.details["bound"]["witnesses"]:
        for offer in sorted(
            _offers(t, where, item), key=lambda x: round(x["mean"], 12)
        ):
            if offer["key"] in seen:
                continue
            seen.add(offer["key"])
            result.append(offer)
            if len(result) == competition.SLOTS:
                return result
    return result


def numerical(t, anchor):
    """Two native numerical starts and the midpoint of the first with the incumbent."""
    f = field.build(t.brief, anchor["model"], None)
    first, second = [fit.initialize(f, t.data, i)[0] for i in (0, 1)]
    mid = 0.5 * (first + np.asarray(anchor["result"]["theta"]))
    return [
        {"model": anchor["model"], "theta": v.tolist()} for v in (first, second, mid)
    ]


def _removal(t, offer, record):
    """Check the realized path, then set only the new gain to zero for replay."""
    result = record["result"]
    active = {(e["source"], e["target"]) for e in result["edges"] if e["active"]}
    visible = (offer["source"], offer["receiver"]) in active and offer[
        "receiver"
    ] in diagnosis.ancestors(active, offer["target"])
    p = np.asarray(result["theta"], float).copy()
    i = offer["gain_index"]
    gain = abs(float(p[i]))
    p[i] = 0.0
    f = field.build(t.brief, offer["model"], None)
    try:
        raw = recovery.assess(t.brief, t.data, f, p)
    except optimize.FAILURES as exc:
        raw = {"issues": [type(exc).__name__]}
    delta = raw["loss"] - result["loss"] if "loss" in raw else None
    return {"issues": raw["issues"], "change": delta, "active": visible, "gain": gain}


def graph_guards(t, offer, record, protections):
    """Apply the larger-equation hurdle even when one old process was displaced."""
    if record["result"] is None or record["review"] is None:
        return record
    reasons = set(record["reasons"])
    compare = {}
    for prior in protections:
        check = audit.compare(prior, record, larger=True)
        compare[prior["slot"]] = check
        reasons.update(check["reasons"])
    drop = _removal(t, offer, record)
    if not drop["active"]:
        reasons.add("inactive_added_route")
    if drop["gain"] <= 1e-10 or (not drop["issues"] and drop["change"] <= 1e-12):
        reasons.add("no_demonstrable_contribution")
    return record | {
        "reasons": sorted(reasons),
        "admissible": not reasons,
        "comparisons": compare,
        "deletion": drop,
    }


def _attempt(ledger, where, offer, kind, i):
    seed = {
        "model": offer["model"],
        "result": {"theta": offer["theta"]},
        "addition": None,
    }
    trial = ledger.attempt(f"{kind}-{i}", kind, seed, where.protections, None)
    if kind == "graph":
        trial = graph_guards(ledger.problem.data, offer, trial, where.protections)
    return trial | {"initial": offer}


def paired(ledger: trials.Ledger, where: Opportunity, winner: dict) -> dict:
    """A paired graph trial replaces a restart, never adds a fourth start."""
    kind = where.details["diagnostic"]
    if kind == "inherit":
        return {}
    if kind not in ("missing_route", "restart") or winner["addition"]:
        raise ValueError("Not eligible for the diagnostic control")
    t = ledger.problem.data
    edits = shortlist(t, where) if kind == "missing_route" else None
    n = competition.SLOTS if edits is None else len(edits)
    starts = numerical(t, winner)[:n]
    result = {
        "restart": [
            _attempt(ledger, where, r, "restart", i) for i, r in enumerate(starts)
        ]
    }
    if edits is not None:
        result["graph"] = [
            _attempt(ledger, where, r, "graph", i) for i, r in enumerate(edits)
        ]
    return result
