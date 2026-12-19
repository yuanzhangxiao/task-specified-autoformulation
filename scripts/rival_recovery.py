"""Fit a diagnostic rival on the caller's fitting complement only.

We test mechanism claims, so admitting only compliant equations would be circular.
Retain target domains and empirical guards, without approving any rival for use.
"""

from __future__ import annotations

import numpy as np

from autoformalism.research import (
    discovery_checks,
    fit_contrasts,
    fit_protection,
    guarded_fit,
    response_shape,
)
from autoformalism.research.fit_feedback import landmarks
from autoformalism.research.staged_fit_search import weights
from scripts.protected_response import _engine


def _measure(engine, params: dict) -> tuple[dict | None, list[str]]:
    """Replay two grids and rebuild the empirical protections for this equation."""
    point = {"parameters": params}
    result = engine.replay(point)
    if result is None:
        return None, point["replay_reasons"]
    fit, score = result
    curves = score["curves"]
    points, events = landmarks(curves, engine.scales)
    return {
        "fit": fit,
        "nmse": score["nmse"],
        "per_target": score["per_target"],
        "events": {
            r["trajectory_id"]: discovery_checks.error([r], engine.scales)[1]
            for r in curves
        },
        "points": points,
        "landmarks": events,
        "contrasts": fit_contrasts.assess(
            engine.contract, engine.train, curves, engine.scales
        ),
        "grid_gap": score["features"]["grid_gap"],
        "reasons": [],
    }, []


def _search(engine, anchor: dict, budget: int, diag: dict) -> dict:
    """Protect levels, reversals and matched responses in a single warm refit."""
    initial = anchor["fit"]["parameters"]
    search = fit_protection.ProtectedSearch(
        engine, anchor, [], budget, shape=response_shape.operator(engine, anchor)
    )
    shot = search.run(initial)
    diag.update(protected_calls=shot["calls"], protected_stop=shot["stop"])
    left = budget - shot["calls"]
    if shot["stop"] == "numerical_failure" and left > 0:
        # Some nonsmooth graphs have no usable AD Jacobian at the start.
        # Spend only the unused allowance. The external guards still apply.
        w = weights(engine.rows, engine.names, [], anchor["points"])
        shot = engine.search(engine.start, w, left)
        diag["fallback_calls"] = shot["calls"]
        shot["calls"] += diag["protected_calls"]
    return shot


def recover(model: dict, variant: dict, train: list[dict], calls: int) -> dict:
    """Return one independently replayed, improving forecast or an abstention.

    The caller binds the exact training subset, re-evaluates fitted claim labels
    and validates omitted-event simulations separately. Counts charge optimization
    batches, including derivatives. Verification replays are separate.
    """
    if type(calls) is not int or calls < 1:
        raise ValueError("Expected a positive solver budget")
    c = model["contract"]
    contract = {k: c[k] for k in ("external_inputs", "targets", "target_domains")} | {
        "required_inputs": c.get("required_inputs", [])
    }
    domains = contract["target_domains"]
    if any(domains.get(k) not in ("positive", "nonnegative") for k in c["targets"]):
        raise ValueError("Unsupported target domain")
    # Balance, offsets, and mechanistic annotations refer to the original model.
    # The diagnostic comparison enforces target domains for both sides.
    spec = variant["spec"]
    e = _engine(
        contract, spec | {"evidence": {}}, train, 0, model["fit"]["rk4_substeps"]
    )
    if e.scales != model["fit"]["scales"]:
        raise ValueError("Expected the original training scales")
    diag = {"free": int(e.free.sum()), "terminal_matches": False}
    result = {
        "status": "unresolved",
        "spec": None,
        "calls": 0,
        "diagnostics": diag,
        "before_nmse": None,
        "after_nmse": None,
        "delta_nmse": None,
    }
    anchor, issues = _measure(e, e.formula["parameters"])
    if anchor is None:
        return result | {"diagnostics": diag | {"initial_errors": issues}}
    result["before_nmse"] = anchor["nmse"]
    if not e.free.any():
        return result | {"status": "fixed"}
    # The independent doubled grid produced the anchor and its caps. Use
    # that grid for the refit and return to the original pair for replay.
    steps = e.substeps
    if steps < 64:
        e.set_resolution(2 * steps)
    diag["optimization_substeps"] = e.substeps
    shot = _search(e, anchor, calls, diag)
    if e.substeps != steps:
        e.set_resolution(steps)
    if not 0 <= shot["calls"] <= calls:
        raise ValueError("Recovery exceeded the optimization budget")
    result["calls"] = shot["calls"]
    settled = bool(shot["terminal_matches"])
    diag.update(stop=shot["stop"], terminal_matches=settled)
    params = shot["parameters"]
    if params is None:
        return result
    trial, issues = _measure(e, params)
    if trial is None:
        return result | {"diagnostics": diag | {"replay_errors": issues}}
    delta = trial["nmse"] - anchor["nmse"]
    result.update(after_nmse=trial["nmse"], delta_nmse=delta)
    diag["grid_gap"] = trial["grid_gap"]
    diag["violations"] = fit_protection.violations(anchor, trial)
    if diag["violations"] or not np.isfinite(delta):
        return result
    if delta >= 0:
        return result | {"status": "unchanged" if settled else "unresolved"}
    interval = guarded_fit.check(e, params)
    diag.update(interval=interval["status"], interval_errors=interval["reasons"])
    if interval["status"] != "passed" or interval["reasons"]:
        return result
    return result | {
        "status": "refit" if settled else "partial",
        "spec": {"graph": e.graph, "formula": e.formula | {"parameters": params}},
    }
