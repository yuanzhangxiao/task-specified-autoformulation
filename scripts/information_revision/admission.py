"""Independent endpoint audits. Optimizer penalties never act as certificates."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts.function_revision import optimize
from scripts.graph_release import locks
from scripts.integration_audit.training import active, cone, edges
from scripts.robust_transfer import backup, menu, solver
from scripts.robust_transfer.surgery import Seed

from . import checks, ports, resolution


def contribution(t, seed, result):
    """Remove the whole introduced readout. Keep its nuisance dynamics fixed.

    Dangling states after ablation are expected. A numerical failure without
    a reliable loss is never positive evidence for the removed route.
    """
    factor = result.get("factor", 1)
    tests = []
    if seed.link:
        link = seed.link
        nodes = cone(active(result), link["target"])
        selected = link["indices"] if "indices" in link else [link["index"]]
        theta = np.array(result["theta"])
        top = max(abs(theta[selected]))
        theta[selected] = 0.0
        tests.append(
            (
                "input",
                selected,
                top,
                link["source"] in nodes,
                replace(seed, theta=theta.tolist()),
            )
        )
    if seed.addition is not None:
        tests.append(
            (
                "function",
                [len(result["theta"]) - 1],
                abs(result["theta"][-1]),
                True,
                replace(seed, addition=None, theta=result["theta"][:-1]),
            )
        )
    findings = []
    for kind, indices, gain, ok, ablated in tests:
        v = resolution.simulate(t, ablated, factor)
        shift = v["loss"] - result["loss"] if "loss" in v else None
        findings.append(
            {
                "term": kind,
                "indices": indices,
                "active": ok,
                "gain": float(gain),
                "issues": v["issues"],
                "loss_change": shift,
                "passed": bool(
                    ok and gain > 1e-10 and shift is not None and shift > 1e-12
                ),
            }
        )
    return findings


def _fine_prior(problem, parent, factor):
    q = Seed.parent(parent)
    result = resolution.at(problem.data, q, factor)
    if result["issues"]:
        raise ArithmeticError("The incumbent did not qualify at this resolution")
    review = resolution.review(problem, q, result)
    return parent | {"result": result, "review": review}


def external(problem, ev, seed, point, prior, *, main):
    """Reapply the inherited trajectory, quantitative and scientific gates."""
    lost = solver.violations(prior, point)
    if menu.supported(problem, prior) and not menu.supported(problem, point):
        lost.append("lost_support")
    if "model" in prior:
        lost.extend(checks.preservation(ev, prior, point))
    if main:
        margin = solver.guard(
            prior, point, link=bool(seed.link), reduced=bool(seed.cut)
        )
        if margin:
            lost.append(margin)
        why = ports.veto(problem, ev, edges(prior["model"]), edges(point["model"]))
        if why:
            lost.append(why)
    return {
        "against": backup.name(prior),
        "lost": sorted(set(lost)),
        "factor": prior["result"].get("factor", 1),
        "loss": prior["result"]["loss"],
    }


def _visible(ev, seed, parent, point):
    link = seed.link
    relevant = [
        p
        for p in ev.missing(edges(parent["model"]))
        if p.target == link["target"] and link["source"] in p.sources
    ]
    if not relevant:
        return None
    return checks.contrast(ev, point, relevant)


def candidate(b, ev, seed, result, slot, held):
    """Admit a model only on its actual active graph and measured response."""
    p = b.problem
    point = {
        "slot": slot,
        "source": "information" if seed.link else "recovery",
        "model": seed.model,
        "addition": seed.addition,
        "result": result,
        "review": None,
        "guards": [],
        "ablation": [],
        "response": None,
        "held": held,
    }
    causes = []
    factor = result.get("factor", 1)
    if result["issues"]:
        causes.append("unqualified_fit")
    else:
        try:
            point["review"] = resolution.review(
                p, replace(seed, theta=result["theta"]), result
            )
            point["ablation"] = contribution(ev.t, seed, result)
            causes.extend(
                "inactive_" + x["term"] for x in point["ablation"] if not x["passed"]
            )
            if seed.link:
                focus = _visible(ev, seed, b.point, point)
                point["response"] = focus
                if focus is not None and not focus["visible"]:
                    causes.append("silent_link")
            if held:
                idx = [ev.t.brief.y.index(k) for k in held]
                a = resolution.values(ev.t, Seed.parent(b.point), factor)[idx]
                q = resolution.values(ev.t, Seed.parent(point), factor)[idx]
                if not np.array_equal(a, q):
                    causes.append("companion_moved")
            guards = point["guards"]
            for i, prior in enumerate([b.point, *b.keep]):
                guards.append(external(p, ev, seed, point, prior, main=i == 0))
            if factor != 1:
                guards.append(
                    external(
                        p, ev, seed, point, _fine_prior(p, b.point, factor), main=True
                    )
                )
            for v in guards:
                causes.extend(v["lost"])
        except optimize.FAILURES as exc:
            causes.append("audit_unresolved_" + type(exc).__name__)
    point.update(admissible=not causes, reasons=sorted(set(causes)))
    return locks.plain(point)


def endpoints(b, ev, seed, fit, slot, *, fine):
    """At most two distinct coefficient vectors, including the precision arm."""
    solver._check(ev.t, seed, fit)
    points = []
    held = fit.get("method", {}).get("held", [])
    for i, raw in enumerate(fit["audits"]):
        trace = [raw]
        if fine:
            trace = resolution.refine(ev.t, replace(seed, theta=raw["theta"]), raw)
        record = candidate(b, ev, seed, trace[-1], f"{slot}.{i}", held)
        points.append(record | {"refinement": trace[1:], "checkpoint": i})
    return points
