"""Issue a locked policy on a whole, outcome-free request. Never combine curves."""

from __future__ import annotations

from scripts.feedback_paths import fit, integrate, issue
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import deploy as prior
from scripts.joint_construction import deploy as domain
from scripts.model_discovery import forecast

from . import backup, invariant, models


def _fit(t, point: dict | None, q: dict):
    if point is None or "readout" in point or point["model"]["hidden"]:
        value = prior.answer(t, {"selected": point, "supported": False}, q)
        return value["curve"]["targets"], value["issues"]
    if point["result"]["issues"]:
        raise ValueError("Ineligible observed equation")
    f = models.build(t.brief, point["model"], point["addition"])
    p = models.allowed(t, f, point["result"]["theta"], False)
    mesh = integrate.Mesh.build(t.brief, t.data.info, [q])
    x, info = fit.check(f, mesh, p)
    if info["issues"]:
        return None, info["issues"]
    (curve,) = mesh.outputs(x, [q], t.brief.task.names("targets"))
    return curve, domain.check(t.brief, q, curve)


def attempt(t, key, value, q):
    try:
        if key.startswith("invariant-"):
            curve = invariant.predict(t.brief, value, q)
            issues = domain.check(t.brief, q, curve)
        else:
            curve, issues = _fit(t, value, q)
    except (ArithmeticError, RuntimeError) as exc:
        return None, ["integration_failed_" + type(exc).__name__]
    if not issues and any(curve[n][0] != v for n, v in q["initial"].items()):
        raise ValueError("Lost exact start")
    return curve, issues


def answer(t, route: dict, q: dict):
    """Stop on the first valid rollout. All substitutions remain unsupported."""
    backup.verify(route)
    issue.schedule_only(t.brief, [q])
    key = route["primary"]
    curve, issues = attempt(t, key, route["selected"], q)
    failed = []
    served = key
    if issues:
        failed.append({"id": key, "issues": issues})
        for alt in route["alternatives"]:
            served = alt["id"]
            curve, why = attempt(t, served, alt["value"], q)
            if not why:
                break
            failed.append({"id": served, "issues": why})
        else:
            served = "persistence"
            curve = domain.constant(q, t.brief)
    return {
        "selected": key,
        "served": served,
        "issues": issues,
        "supported": bool(route["supported"] and not issues),
        "curve": {"time": q["time"], "targets": curve, "fallback": bool(issues)},
    }, failed


def batch(t, packet: str, route: dict, question: dict, reverse=False):
    """Issue once per event and keep failure evidence separate from each forecast."""
    slots = forecast.validate(t.brief, packet, question)
    output = {}
    failures = {}
    for k in sorted(slots, reverse=reverse):
        f, why = answer(t, route, slots[k])
        output[k] = {"design": ids.content_hash(slots[k]), "forecast": f}
        failures[k] = why
    return output, failures
