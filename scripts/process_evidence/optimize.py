"""Bounded reoptimization with replayable ordinary and contrast objectives."""

from __future__ import annotations

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.feedback_paths.public import Brief
from scripts.joint_fitting import objective, recovery

from . import coordinates, loss


def edges(b, spec, theta, mesh, state):
    p = spec.check(theta)
    m = mesh.batch
    reset = m.reset.astype(bool)
    j = b.u.index(spec.source)
    y0 = np.repeat(m.initials[0], m.sizes)
    u0 = np.repeat(m.left[j, reset], m.sizes)
    y = np.r_[state[0], m.initials[0]]
    u = np.r_[m.right[j], m.left[j, reset]]
    z = np.r_[
        spec.transform(state[0], p)
        - spec.transform(y0, p)
        - p["response"] * (spec.change(m.right[j], p) - spec.change(u0, p)),
        m.reset[reset] * 0.0,
    ]
    ds = np.ones_like(y)
    if spec.link == "log":
        ds = y
    if spec.link == "odds":
        ds = y * (1 - y / (spec.maximum + p["margin"]))
    dz = (
        -p["return"]
        * {"linear": 1.0, "quadratic": 2 * y, "cubic": 3 * y * y, "mixed": 1.0}[
            spec.feedback
        ]
    )
    dz = dz * np.ones_like(y) - p.get("third", 0.0) * 3 * y * y
    w = p.get("width", 1.0)
    du = {
        "level": np.ones_like(u),
        "sat": w / (w + np.abs(u)) ** 2,
        "asinh": 1 / np.sqrt(w * w + u * u),
        "tanh": (1 - np.tanh(u / w) ** 2) / w,
        "log": 1 / (w + np.abs(u)),
        "ratio": 1 / (w + np.abs(u)) - 1 / (w + p.get("gap", 1.0) + np.abs(u)),
    }[spec.drive]
    records = []
    for s, t, d, v, h in (
        (spec.source, spec.target, ds * p["response"] * du, u, y),
        (spec.target, "z1", dz, y, z),
        ("z1", spec.target, ds, z, y),
    ):
        if not np.isfinite(d).all():
            raise ArithmeticError("Nonfinite response slope")
        strength = float(np.max(abs(d)) * np.ptp(v) / max(1.0e-8, np.ptp(h)))
        active = bool(strength >= fit.ACTIVE and np.max(abs(d)) > 1.0e-10)
        records.append(
            {
                "source": s,
                "target": t,
                "min": float(np.min(d)),
                "max": float(np.max(d)),
                "strength": strength,
                "active": active,
                "sign": ("+" if np.max(d) > 0 else "-") if active else "zero",
                "relation": "observed" if t == spec.target else "rate",
            }
        )
    return records


def audit_link(
    b: Brief, data: integrate.Data, spec: coordinates.Link, theta: np.ndarray
):
    x, status = coordinates.replay(b, spec, data.mesh, theta)
    record = status | {"theta": theta.tolist()}
    if status["issues"]:
        return record
    # Without a genuine memory, do not claim compensation.
    trace = edges(b, spec, theta, data.mesh, x)
    active = {(r["source"], r["target"]) for r in trace if r["active"]}
    issues = graph.missing(b, ("z1",), active)
    if not spec.edges <= active:
        issues.append("inactive integral response")
    e = (x - data.reference) * data.mesh.weight[:, None]
    sections = np.split(e, data.mesh.batch.sizes.cumsum()[:-1], axis=1)
    parts = np.array([np.mean(r**2, axis=1) for r in sections])
    return record | {
        "edges": trace,
        "issues": issues,
        "loss": float(np.mean(parts)),
        "per_event": parts.mean(axis=1).tolist(),
        "per_target": parts.mean(axis=0).tolist(),
        "interior_equilibrium": spec.equilibrium(spec.check(theta)),
    }


def score(data, values, pairs):
    error = (values - data.reference) * data.mesh.weight[:, None]
    sections = np.split(error, data.mesh.batch.sizes.cumsum()[:-1], axis=1)
    primary = float(np.mean([np.mean(v**2) for v in sections]))
    landmark = loss.Design(data.mesh.batch.sizes, pairs).apply(error)
    return primary, float(landmark @ landmark)


def trajectory(b, data, option, theta):
    """Replay an eligible point. No observed resets."""
    if "readout" in option:
        law = coordinates.Link.restore(b, option["readout"])
        x, status = coordinates.replay(b, law, data.mesh, theta)
    else:
        model = graph.restore(b, option["model"])
        f = integrate.Field.build(b, model)
        x, status = fit.check(f, data.mesh, theta)
    if status["issues"]:
        raise ValueError("Replayed point has numerical issues")
    return x[: len(b.y)]


def attempt(
    b: Brief,
    data: integrate.Data,
    option: dict,
    pairs: list[dict],
    *,
    budget: int = loss.LIMIT,
):
    """Use the same total allowance from the same initialization in each arm."""
    if type(budget) is not int or not 1 <= budget <= loss.LIMIT:
        raise ValueError("Invalid call limit")
    start = option["start"]
    if (
        type(start) is not int
        or start not in (0, 1)
        or ("readout" in option) == ("model" in option)
    ):
        raise ValueError("Expected one registered parameterization")
    work = {}
    spec = field = None
    if "readout" in option:
        spec = coordinates.Link.restore(b, option["readout"])
        lo, hi = spec.bounds()
        p = np.array(option["initial"])
        spec.check(p)
        sim = coordinates.Solver(b, spec, data.mesh, integrate.CHECK, tangent=True)
    else:
        model = graph.restore(b, option["model"])
        field = integrate.Field.build(b, model)
        p, lo, hi = fit.initialize(field, data, start)
        sim = integrate.Integrator(field, data.mesh, integrate.CHECK, tangent=True)
        if option.get("initial") is not None:
            p = np.array(option["initial"])
        elif budget > 12:
            window = loss.Fit(data, field, objective.windows(sim, data), [], 10)
            p = window.solve(p, lo, hi)
            work["window"] = window.log()
    used = sum(q["calls"] for q in work.values())
    roll = loss.Fit(data, field, sim.run, pairs, budget - used)
    roll.solve(p, lo, hi)
    work["whole"] = roll.log()
    calls = used + roll.calls
    if calls > budget:
        raise ValueError("Work over budget")
    trials = []
    checked = []
    for item in sorted(
        (pt for pt in roll.points if pt.feasible), key=lambda pt: pt.loss
    ):
        if len(checked) >= 2:
            break
        theta = item.theta
        if any(np.max(abs(theta - q) / (1 + abs(q))) < 1.0e-5 for q in checked):
            continue
        checked.append(theta)
        report = (
            recovery.assess(b, data, field, theta)
            if field
            else audit_link(b, data, spec, theta)
        )
        trials.append(report)
        if not report["issues"]:
            y = trajectory(b, data, option, theta)
            main, focal = score(data, y, pairs)
            if not np.isclose(main, report["loss"], rtol=1e-10, atol=1e-13):
                raise ArithmeticError("Inconsistent audited training loss")
            report.update(landmark=focal, objective=main + focal)
    viable = [v for v in trials if not v["issues"]]
    result = (
        min(viable, key=lambda v: v["objective"])
        if viable
        else (trials[0] if trials else {"issues": ["no feasible trajectory"]})
    )
    diagnostics = {
        "calls": calls,
        "budget": budget,
        "work": work,
        "trials": trials,
        "audit_integrations": 2 * (len(trials) + len(viable)),
    }
    return {"option": option, "result": result, "diagnostic": diagnostics}
