"""Validate the fitted vector before recommending any change to its equations."""

from __future__ import annotations

from scripts.flow_verifier import adaptive, engine, observation, precision
from scripts.graph_release import locks
from scripts.hypothesis_selection import policy
from scripts.mechanism_effects import measure, system

from . import decisions


def recheck(t, ctx, trial, finding: dict, actor: str) -> dict:
    """Repeat the whole matched vector with independent integrators at fixed theta."""
    q = decisions.claim(finding)
    cmp = ctx.steps[q]
    sch = cmp.schedule
    e = finding["evidence"]
    if (
        actor not in decisions.precision_actors(finding)
        or sch is None
        or [s["established"] for s in cmp.steps] != e["expected"]
    ):
        raise ValueError("No fixed-parameter replay allowed")
    m, _ = engine.restore(t, trial, ctx)
    sys = system.fitted(t.brief, t.data.mesh, trial)
    f = observation.Field.bind(
        sys, t.data.mesh, m.r, m.field.starts(m.theta) if m.field else None
    )
    steps = sys.fine * measure.MAX_FACTOR
    k = t.brief.y.index(q.target)
    common = {"actor": actor, "steps": steps, "pairs": len(sch.pairs)}
    try:
        a = observation.solve(
            f, *observation.kernels(f, (actor,)), sch, q.target, steps
        )
        b = adaptive.simulate(f, sch, actor, q.target, steps)
    except ArithmeticError:
        return common | {"pass": False, "reason": "integration_failed", "points": []}
    points = []
    for x, y, p, sign in zip(a, b, sch.pairs, e["expected"], strict=True):
        ref = m.predictions[[p.off, p.on], k, : p.end + 1]
        verdict = precision.evaluate_pair(x, y, ref, float(f.mesh.unit[k]), p, sign)
        points.append({"on": p.on, "off": p.off, **verdict})
    return common | {
        "pass": bool(points) and all(v["pass"] for v in points),
        "points": points,
    }


def refine(t, ctx, trial, f: dict) -> dict:
    """Keep the original evidence even if the reason for the decision changes."""
    results = [
        recheck(t, ctx, trial, f, actor) for actor in decisions.precision_actors(f)
    ]
    if not results:
        return f
    changed = f | {"refinement": results}
    if any(r["pass"] for r in results):
        changed.update(status="consistent", basis="same_actor_two_solvers")
    return changed


def evaluate(t, ctx, trial) -> dict:
    """The very same executable requirements grade incumbents, restarts and edits."""
    hard, opt, cost, p = engine.assess_one(t, trial, ctx)
    tests = [refine(t, ctx, trial, c) for c in hard]
    row = {
        "loss": trial["result"]["loss"],
        "cost": cost,
        "optional": opt,
        "checks": tests,
        "pattern": policy.signature(p, tests),
    }
    current = decisions.candidate("trial", row)
    initial = decisions.candidate("trial", row | {"checks": hard})
    return locks.plain(
        row
        | {
            "grade": current.grade("protected"),
            "original_grade": initial.grade("protected"),
            "coarse": hard if tests != hard else None,
            "routes": [decisions.route(v) for v in tests],
        }
    )


def confirm(fresh: dict, old: dict):
    """Names and display-specific auxiliary data are irrelevant to scientific parity."""
    if (
        fresh["original_grade"] != old["grade"]
        or fresh["loss"] != old["loss"]
        or list(fresh["cost"]) != list(old["cost"])
    ):
        raise ValueError("Inconsistent incumbent")
    for group in ["checks", "optional"]:
        a = (fresh.get("coarse") or fresh[group]) if group == "checks" else fresh[group]
        for x, y in zip(a, old[group], strict=True):
            if decisions.identity(x) != decisions.identity(y) or any(
                x.get(k) != y.get(k) for k in ("status", "basis", "veto")
            ):
                raise ValueError("Recomputed scientific finding changed")
