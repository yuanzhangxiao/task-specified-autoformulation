"""Conditional delete-group diagnostics for a fixed, already nominated edit.

Only the old coefficients, edit specification and previous protections are
inherited. Both local refits start at the same zero-gain point. These are
stress tests of one direction, never permission to replace a fitted model.
"""

from __future__ import annotations

from statistics import fmean

import numpy as np

from autoformalism.research import (
    conditional_edits,
    discovery_checks,
    fit_contrasts,
    integrated_forecast,
)
from autoformalism.research import (
    equation_sensitivity as es,
)
from autoformalism.research import (
    trajectory_function_fitting as solver,
)
from autoformalism.staged_topology import content_hash
from scripts import matched_level_refit as ordinary
from scripts import matched_paired_refit as paired
from scripts import refit_feedback

GROUPS = 2
ARMS = ("control", "revision")


def split(events: list[str], pairs: list[dict]) -> list[dict]:
    """Keep every mandatory intervention and its mate in both complements."""
    ids = set(events)
    fixed = {p[s] for p in pairs for s in ("on", "off")}
    if (
        not fixed <= ids
        or len(ids) != len(events)
        or any(p["on"] == p["off"] for p in pairs)
        or any(not k.startswith("train_") for k in events)
    ):
        raise ValueError("Invalid event or unmatched intervention")
    ranked = sorted(ids - fixed, key=lambda k: content_hash(["stability-v1", k]))
    if len(ranked) < GROUPS * 2:
        return []
    result = []
    for i in range(GROUPS):
        held = sorted(ranked[i::GROUPS])
        result.append(
            {"fit": sorted(ids - set(held)), "held": held, "fixed": sorted(fixed)}
        )
    return result


def _subset(report: dict, engine, gain: str) -> dict:
    """Slice the existing loss/response guards and change SD units consistently."""
    ids = {r.trajectory_id for r in engine.rows}
    fit = report["fit"]
    factor = {n: (fit["scales"][n] / sd) ** 2 for n, sd in engine.scales.items()}
    events = {
        k: {n: v * factor[n] for n, v in row.items()}
        for k, row in report["events"].items()
        if k in ids
    }
    means = {n: fmean(x[n] for x in events.values()) for n in engine.names}
    pairs = report["contrasts"]["pairs"]
    kept = [r for r in pairs if {r["on"], r["off"]} <= ids]
    if any(r["mandatory"] and r not in kept for r in pairs):
        raise ValueError("Split removed a protected response")
    features = {
        k: ({i: v for i, v in x.items() if i in ids} if k.startswith("remove_") else x)
        for k, x in report["audit"]["features"].items()
    }
    return {
        "fit": fit
        | {"parameters": fit["parameters"] | {gain: 0.0}, "scales": engine.scales},
        "events": events,
        "per_target": means,
        "nmse": fmean(means.values()),
        "points": [p for p in report["points"] if p["trajectory_id"] in ids],
        "audit": {"features": features},
        "contrasts": {
            "pairs": kept,
            "scope": fit_contrasts.scope(engine.contract, engine.train, engine.scales),
        },
        "response_shape": {"pairs": report.get("response_shape", {}).get("pairs", [])},
    }


def _neutral(packet: dict, proposal: dict, rows: list[dict]) -> tuple[dict, str]:
    """Recompute active coordinates and scales using only the inner fit events."""
    (gain,) = (
        proposal["formula"]["parameters"].keys() - packet["fit"]["parameters"].keys()
    )
    if proposal["formula"]["parameters"][gain] != 0.0:
        raise ValueError("Non-neutral gain")
    subset = {k: packet[k] for k in ("contract", "seed", "fit")} | {
        "spec": proposal,
        "train": rows,
        "curves": [
            c
            for c in packet["curves"]
            if c["trajectory_id"] in {r["trajectory_id"] for r in rows}
        ],
    }
    e = refit_feedback.engine_for(subset)
    if fit_contrasts.opportunities(e.contract, rows)["blockers"]:
        raise ValueError("Missing schedule evidence")
    for key in ("report", "restricted", "original"):
        if key in packet:
            subset[key] = _subset(packet[key], e, gain)
    report = subset["report"]
    report["contrasts"] = fit_contrasts.assess(
        e.contract, rows, subset["curves"], e.scales
    )
    report["response_shape"] = ordinary.response_shape.assess(report, subset["curves"])
    p = packet["fit"]["parameters"] | {gain: 0.0}
    subset["fit"] = packet["fit"] | {
        "graph_sha256": content_hash(proposal["graph"]),
        "formula_sha256": content_hash(proposal["formula"]),
        "parameters": p,
        "effective_sources": solver._effective_sources(
            proposal["graph"], proposal["formula"], p
        ),
        "scales": e.scales,
    }
    integrated_forecast._verify(e.contract, proposal, subset["fit"])
    return subset, gain


def _problems(inner: dict, gain: str, focus: str):
    """Use the existing solver guards, recomputed on each inner subset."""
    if "restricted" in inner:
        data = paired.inputs(inner, 3)
        if data is None:
            raise ValueError("No paired evidence")
        search = paired.screen.extra.Protected(
            inner, inner, data["evidence"], data["choice"]["chosen"]["keys"], focus, 3
        )
        events, selected = search.now.events, data["choice"]["events"]
    else:
        search = ordinary._Levels(inner, 3)
        events, selected = search.events, search.selected
        if search.focus != focus:
            raise ValueError("Focus changed")
    if search.names[-1] != gain:
        raise ValueError("Lost new coordinate")
    errors, _, matrix = search.evaluate(np.zeros(len(search.names)), True)
    if np.max(abs(errors[..., 0] - search.reference[..., 0])) > 1e-10:
        raise ValueError("Neutral step changed predictions")
    _, _, metrics = es.levels(
        errors, search.e.names, events, focus=focus, selected=selected
    )
    if "restricted" in inner:
        for key, j, a, b, _, phases in search.now.regions:
            diff = errors[j, a] - errors[j, b]
            metrics.append(es.Objective(key + "/waveform", diff))
            metrics.extend(
                es.Objective(key + "/" + k, diff[v]) for k, v in phases.items()
            )
    return search, conditional_edits.incremental(
        metrics, search.lo, search.hi, slacks=matrix[1:]
    )


def refit(packet: dict, proposal: dict, fit_ids: list[str], focus: str) -> dict:
    """Compare the two nested constrained steps and replay on inner fitting rows."""
    rows = [r for r in packet["train"] if r["trajectory_id"] in fit_ids]
    if sorted(r["trajectory_id"] for r in rows) != sorted(fit_ids) or set(
        fit_ids
    ) & set(packet["omitted"]):
        raise ValueError("Invalid inner training rows")
    inner, gain = _neutral(packet, proposal, rows)
    search, study = _problems(inner, gain, focus)
    if study["status"] == "unresolved":
        return {"status": "unresolved", "reason": "local solve"}
    result = {k: study[k] for k in ("status", "increment", "threshold", "loss")}
    result.update(gain=gain, scales=search.e.scales, focus=focus, fit=fit_ids)
    for arm, key in zip(ARMS, ("parent", "child"), strict=True):
        step = np.array(study[key]["step"] + ([0.0] if arm == "control" else []))
        _, _, replay = search.evaluate(step)
        params = dict(zip(search.e.keys, search.decode(step).tolist(), strict=True))
        if arm == "control" and params.pop(gain) != 0:
            raise ValueError("Control used the added gain")
        result[arm] = {
            "parameters": params,
            "objective": float(replay[0, 0]),
            "violated_guards": int((replay[1:, 0] < -paired.solver.SEARCH_SLACK).sum()),
            "minimum_slack": float(replay[1:, 0].min()),
        }
    return result


def _score(model: dict, params: dict, scales: dict, held: list[dict]) -> dict:
    """Both grids and the interval audit receive only permitted initial signals."""
    spec = model["spec"]
    fit = model["fit"] | {
        "parameters": params,
        "scales": scales,
        "effective_sources": solver._effective_sources(
            spec["graph"], spec["formula"], params
        ),
    }
    temporary = {k: v for k, v in model.items() if k != "artifact_sha256"} | {
        "fit": fit
    }
    proposal = temporary | {"artifact_sha256": content_hash(temporary)}
    pred = integrated_forecast.predict(
        proposal, [integrated_forecast.inputs(r) for r in held]
    )
    return {
        r["trajectory_id"]: discovery_checks.error(
            [{"observed": r["targets"], "predicted": y}], scales
        )[1]
        for r, y in zip(held, pred, strict=True)
    }


def score(models: dict, locked: dict, held: list[dict]) -> dict:
    """Use withheld rows once, with no retry or feedback into the step."""
    if set(locked["fit"]) & {r["trajectory_id"] for r in held}:
        raise ValueError("Held events overlap fitting rows")
    return {
        a: _score(models[a], locked[a]["parameters"], locked["scales"], held)
        for a in ARMS
    }
