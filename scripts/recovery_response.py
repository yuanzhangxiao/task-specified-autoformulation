"""Stress-test rare input fits with training-only direction and margin evidence."""

from __future__ import annotations

import numpy as np

from autoformalism.research import staged_fitted_direction as direction
from scripts.profile_recovery import Profile


def directions(profile):
    """Infer direction only from consistent isolated doses on a required path."""
    e = profile.e
    rows = {r.trajectory_id: r for r in e.rows}
    rules = []
    for path in e.contract.get("required_paths", []):
        u, y = path["source"], path["target"]
        if u not in e.contract["external_inputs"] or y not in e.names:
            continue
        votes = {}
        for p in profile.contrasts["pairs"]:
            if not p["informative"] or (p["driver"], p["target"]) != (u, y):
                continue
            on, off = rows[p["on"]], rows[p["off"]]
            diff = np.subtract(on.inputs[u], off.inputs[u])
            if np.min(diff) < 0 or np.max(diff) <= 0 or p.get("changed_auxiliaries"):
                continue
            votes[p["on"]] = int(np.sign(p["observed"]))
        if (
            len(votes) >= 2
            and len(set(votes.values())) == 1
            and 0 not in votes.values()
        ):
            rules.append((u, y, next(iter(votes.values()))))
    return rules


def leading(model, ca, driver, target):
    """Sum products through the shortest active chains after algebraic substitution."""
    x = ca.SX.sym("x", len(model.states))
    u = ca.SX.sym("u", len(model.forcings))
    p = ca.SX.sym("p", len(model.parameters))
    h = ca.SX.sym("dt")
    rhs = ca.substitute(ca.jacobian(model.step(x, p, u, u, h), h), h, 0)
    y = model.observe(x, p, u)[model.targets.index(target)]
    b = ca.jacobian(rhs, u)[:, model.forcings.index(driver)]
    a = ca.jacobian(rhs, x)
    c = ca.jacobian(y, x)
    gain = ca.jacobian(y, u)[model.forcings.index(driver)]
    for order in range(len(model.states) + 1):
        if not gain.is_zero():
            if ca.depends_on(gain, x) or ca.depends_on(gain, u):
                return None
            return order, ca.Function(
                "response_gain", [p], [gain, ca.jacobian(gain, p)]
            )
        gain = c @ b
        b = a @ b
    return None


def project(e, anchor, second):
    """Reopen gains for low-level and direction protection at fixed dynamics."""
    profile = Profile(e)
    scales = direction._scales(e.rows)
    dt = min(np.median(np.diff(r.time)) for r in e.rows)
    gradients = []
    rhs = []
    rules = []
    x = e.vector(anchor)
    for u, y, sign in directions(profile):
        lead = leading(e.model, e.model.ca, u, y)
        if lead:
            order, fun = lead
            scale = sign * scales[u] / scales[y] * dt**order
            value, jac = fun(x)
            gradients.append(np.asarray(jac).ravel()[profile.ids] * scale)
            rhs.append(1e-5 - float(value) * scale)
            rules.append((u, y, scale, fun))
    for j, name in enumerate(e.names):
        if not e.spec["evidence"].get("offsets", {}).get(name):
            floor = max(0.0, float(np.min(e.obs[j]))) * 0.9
            profile.floor[j] = np.maximum(profile.floor[j], floor)
    result = profile.solve(
        anchor, second=second, constraints=(np.asarray(gradients), np.asarray(rhs))
    )
    p = e.vector(result["parameters"])
    checks = []
    for j, (u, y, scale, fun) in enumerate(rules):
        after = float(fun(p)[0]) * scale
        before = 1e-5 - rhs[j]
        if after <= 0 or not np.isclose(
            after, before + gradients[j] @ (p - x)[profile.ids], atol=1e-8
        ):
            raise ArithmeticError("Unconfirmed leading response")
        checks.append(
            {"source": u, "target": y, "before": float(before), "after": float(after)}
        )
    return result | {
        "directions": checks,
        "initial": result["start"],
        "success": True,
        "calls": result["rollouts"],
        "conditional_on": sorted(set(e.keys) - set(profile.names)),
    }
