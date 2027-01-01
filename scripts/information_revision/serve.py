"""A forecast from one checked model and schedule. No target vector input."""

from __future__ import annotations

from scripts.feedback_paths import integrate, issue
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import deploy as domain
from scripts.model_discovery import forecast
from scripts.robust_transfer import backup, deploy, models
from scripts.robust_transfer import issue as service

from . import resolution


def _dense(t, point, q):
    """Replay the qualified precision between knots without changing the inputs."""
    fp = point["result"]
    factor = fp["factor"]
    if factor not in resolution.FACTORS[1:] or fp["issues"] or point["addition"]:
        raise ValueError("Unqualified refined model")
    f = models.build(t.brief, point["model"], None)
    coeff = models.allowed(t, f, fp["theta"], False)
    try:
        finer = resolution.schedule(q, factor)
        mesh = integrate.Mesh.build(t.brief, t.data.info, [finer])
        x, stats = resolution.check(f, mesh, coeff, factor)
        if stats["issues"]:
            return None, stats["issues"]
        (curve,) = mesh.outputs(x, [finer], t.brief.task.names("targets"))
        if issues := domain.check(t.brief, finer, curve):
            return None, issues
        result = {k: v[::factor] for k, v in curve.items()}
        return result, domain.check(t.brief, q, result)
    except (ArithmeticError, RuntimeError) as exc:
        return None, ["integration_failed_" + type(exc).__name__]


def answer(t, route, q):
    """Keep exactly the old service and ordering for ordinary-mesh primaries."""
    backup.verify(route)
    issue.schedule_only(t.brief, [q])
    point = route["selected"]
    if point is None or point["result"].get("factor", 1) == 1:
        return deploy.answer(t, route, q)
    curve, issues = _dense(t, point, q)
    failed = []
    served = route["primary"]
    if issues:
        failed.append({"id": served, "issues": issues})
        for option in route["alternatives"]:
            served = option["id"]
            curve, why = deploy.attempt(t, served, option["value"], q)
            if not why:
                break
            failed.append({"id": served, "issues": why})
        else:
            served = "persistence"
            curve = domain.constant(q, t.brief)
    return {
        "selected": route["primary"],
        "served": served,
        "issues": issues,
        "supported": bool(route["supported"] and not issues),
        "curve": {"time": q["time"], "targets": curve, "fallback": bool(issues)},
    }, failed


def batch(t, packet, route, question, *, reverse=False):
    """Expose every failed primary and alternate attempt with an exact start."""
    designs = forecast.validate(t.brief, packet, question)
    responses, log = {}, {}
    for slot in sorted(designs, reverse=reverse):
        q = designs[slot]
        value, trace = answer(t, route, q)
        responses[slot] = {"design": ids.content_hash(q), "forecast": value}
        log[slot] = trace
    service.check(t.brief, packet, question, route, responses, log)
    return responses, log
