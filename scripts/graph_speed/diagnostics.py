"""Training screens independent of the observation names or event order."""

from __future__ import annotations

from copy import copy
from statistics import fmean

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import audit
from scripts.graph_choice import selection
from scripts.graph_findings import replay
from scripts.shape_response import criteria, landmarks

from .solver import Solver


def pathways(g, requests, point, changes):
    """Replicate the parent feedback family's finite intervention diagnostics."""
    regular = Solver(g, requests, changes, 2, tangent=False)
    curves = regular(point)

    def effect(arrays):
        return float(
            np.sqrt(
                fmean(
                    float(np.mean((z - v) ** 2))
                    for z, v in zip(curves, arrays, strict=True)
                )
            )
        )

    cut = copy(g)
    cut.cut = True
    idle = [
        {
            **q,
            "inputs": {
                g.model["input"]: [g.model["scales"]["input_origin"]] * len(q["time"])
            },
        }
        for q in requests
    ]
    result = {
        "memory_to_loop": effect(Solver(cut, requests, changes, 2, False)(point)),
        "command": effect(Solver(g, idle, changes, 2, False)(point)),
    }
    indices = (4, 5) if g.kind == "cycle" else (2, 3)
    for i in (0, 13, *indices):
        other = np.array(point, copy=True)
        other[list(g.free).index(i)] *= 0.0 if i == 0 else 0.95
        result[g.table[i][0]] = effect(regular(other))
    return {"effects": result, "eligible": min(result.values()) > 1e-5}


def check(g, contract, requests, point, edits):
    g.validate(point, edits)
    if g.kind == "compact":
        coeffs = {
            k: float(v) for (k, _, _), v in zip(g.table, g.unpack(point), strict=True)
        }
        report = audit.check(contract, {"graph": g.g, "coefficients": coeffs})
    else:
        report = pathways(g, requests, point, edits)
    if edits and edits[0] not in g.candidates(point):
        return {**report, "lost_driver": True, "eligible": False}
    return report


def refine(g, requests, point, edits, scales):
    """Repeat on successively finer schedules before checking the fitted rows."""
    last = Solver(g, requests, edits, 2, False).predict(point)
    checks = []
    for factor in (4, 8, 16):
        current = Solver(g, requests, edits, factor, False).predict(point)
        gap = max(
            max(replay.difference(x, y, scales).values())
            for x, y in zip(last, current, strict=True)
        )
        checks.append({"factor": factor, "sd": gap})
        if gap < 1e-4:
            return current, checks
        last = current
    raise ArithmeticError("Unresolved integration error")


def measure(g, rows, scales, domains, contract, point, edits):
    requests = [inputs(r) for r in rows]
    extra = check(g, contract, requests, point, edits)
    curves, mesh = refine(g, requests, point, edits, scales)
    support = landmarks.support(rows)
    driver = support[0] if len(support) == 1 else {"events": {}}
    metrics = criteria.stage(rows, curves, scales, driver, domains)
    return metrics, {"scores": criteria.report(metrics), "checks": extra, "mesh": mesh}


def compare(old, new, passed):
    """No lost intervention, domain, successful pulse or output accuracy."""
    result = selection.compare(old, new, None)
    reasons = list(result["reasons"])
    if not passed:
        reasons.append("graph_audit")
    if any(v > old["per_target"][k] for k, v in new["per_target"].items()):
        reasons.append("target_loss")
    lost = []
    for e, items in old["pulses"]["features"].items():
        for k, v in items.items():
            if (
                v["informative"]
                and not v["error"]
                and new["pulses"]["features"][e][k]["error"]
            ):
                lost.append([e, k])
    if lost:
        reasons.append("lost_peak")
    return {
        "accepted": result["strict"] and not reasons,
        "lost_peaks": lost,
        "lost": result["lost"],
        "gained": result["gained"],
        "reasons": reasons,
    }
