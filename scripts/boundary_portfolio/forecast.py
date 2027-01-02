"""Issue the selected field directly. Backup and persistence retain their identity."""

from __future__ import annotations

from scripts.feedback_paths import fit, integrate, issue
from scripts.formal_evaluation import identity as ids
from scripts.information_revision import serve
from scripts.joint_construction import deploy as domain
from scripts.model_discovery import forecast
from scripts.robust_transfer import backup, deploy
from scripts.robust_transfer import issue as service

from . import derive


def _amended(t, point, q):
    """Rebuild and integrate the augmented field before testing signs and precision."""
    f, beta = derive.restore(t, point)
    mesh = integrate.Mesh.build(t.brief, t.data.info, [q])
    try:
        x, info = fit.check(f, mesh, beta)
        if info["issues"]:
            return None, info["issues"]
        (curve,) = mesh.outputs(x, [q], t.brief.task.names("targets"))
        why = domain.check(t.brief, q, curve)
    except (ArithmeticError, RuntimeError) as exc:
        return None, ["integration_failed_" + type(exc).__name__]
    if not why and any(curve[k][0] != v for k, v in q["initial"].items()):
        raise ValueError("Changed initial value")
    return curve, why


def answer(t, route, q):
    point = route["selected"]
    if not point or point.get("source") != "terminal":
        return serve.answer(t, route, q)
    backup.verify(route)
    issue.schedule_only(t.brief, [q])
    primary = route["primary"]
    curve, issues = _amended(t, point, q)
    failures = []
    key = primary
    if issues:
        failures.append({"id": key, "issues": issues})
        for alt in route["alternatives"]:
            key = alt["id"]
            curve, why = deploy.attempt(t, key, alt["value"], q)
            if not why:
                break
            failures.append({"id": key, "issues": why})
        else:
            key = "persistence"
            curve = domain.constant(q, t.brief)
    return {
        "selected": primary,
        "served": key,
        "issues": issues,
        "supported": bool(route["supported"] and not issues),
        "curve": {"time": q["time"], "targets": curve, "fallback": bool(issues)},
    }, failures


def batch(t, packet, route, question, *, reverse=False):
    requests = forecast.validate(t.brief, packet, question)
    responses, log = {}, {}
    for name in sorted(requests, reverse=reverse):
        q = requests[name]
        value, trace = answer(t, route, q)
        responses[name] = {"design": ids.content_hash(q), "forecast": value}
        log[name] = trace
    service.check(t.brief, packet, question, route, responses, log)
    return responses, log
