"""Two fixed, independently bounded continuations of an authenticated ODE trial."""

from __future__ import annotations

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.feedback_paths.public import Brief
from scripts.feedback_paths.trials import charge

from .objective import Objective, Point, windows

LIMIT = 36
WINDOW = 10
RETRACT = 4
CANDIDATES = 2
ZERO = {"local": 0, "rollout": 0, "unstable": 0, "audits": 0}


def _bounds(p: np.ndarray, low: np.ndarray, high: np.ndarray) -> None:
    if (
        p.shape != low.shape
        or not np.isfinite(p).all()
        or (p < low).any()
        or (p > high).any()
    ):
        raise ValueError("Outside original coefficient bounds")


def assess(
    brief: Brief, data: integrate.Data, field: integrate.Field, p: np.ndarray
) -> dict:
    """Reproduce the original two-grid and net activity gate and training loss."""
    x, status = fit.check(field, data.mesh, p)
    result = {"theta": p.tolist(), **status}
    if status["issues"]:
        return result
    edges = fit.edge_profile(field, data.mesh, x, p)
    active = {(e["source"], e["target"]) for e in edges if e["active"]}
    diff = (x[: len(brief.y)] - data.reference) * data.mesh.weight[:, None]
    segments = np.split(diff, np.cumsum(data.mesh.batch.sizes)[:-1], axis=1)
    scores = np.array([np.mean(s**2, axis=1) for s in segments])
    return result | {
        "edges": edges,
        "issues": graph.missing(brief, field.model.z, active),
        "loss": float(scores.mean()),
        "per_target": scores.mean(axis=0).tolist(),
        "per_event": scores.mean(axis=1).tolist(),
    }


def verify(
    brief: Brief, data: integrate.Data, field: integrate.Field, record: dict
) -> int:
    """Re-integrate a saved point. A failure with no endpoint has nothing to replay."""
    if "theta" not in record:
        if {k: v for k, v in record.items() if k != "work"} != {
            "issues": ["no stable domain-respecting trial"]
        }:
            raise ValueError("Missing endpoint")
        return 0
    _, low, high = fit.initialize(field, data, 0)
    p = np.asarray(record["theta"], dtype=float)
    _bounds(p, low, high)
    actual = assess(brief, data, field, p)
    if actual != {k: v for k, v in record.items() if k != "work"}:
        raise ValueError("Endpoint does not reproduce the saved record")
    return 2


def _alternative(
    field: integrate.Field, data: integrate.Data, start: int
) -> np.ndarray:
    """Two dimensionless excitation scales, independent of the primary endpoint."""
    p, low, high = fit.initialize(field, data, start)
    speed = fit.rate(data) * (1.0 if start == 0 else 0.2)
    for i, flow in enumerate(field.model.flows):
        if flow.free:
            p[i] = (0.1 if start == 0 else -0.1) * speed
        else:
            p[i] = speed if flow.factors else speed / 2
    for j in field.widths.values():
        p[j] = 1.8 if start == 0 else 0.16
    for j in field.initials.values():
        p[j] = 0.15 if start == 0 else 1.5
        if low[j] < 0 and start == 0:
            p[j] *= -1
    return np.clip(p, low, high)


def _retract(roll: Objective, anchor: np.ndarray | None) -> Objective:
    """Probe toward a low-loss sign violation without assuming a convex domain."""
    extra = Objective(roll.field, roll.data, roll.kernel, RETRACT)
    extra.status = "unused"
    if not roll.history:
        return extra
    trial = min(roll.history, key=lambda h: h.loss)
    if trial.feasible:
        return extra
    feasible = [v for v in roll.history if v.feasible]
    right = trial.theta
    if feasible:
        left = min(feasible, key=lambda h: h.loss).theta
    elif anchor is not None:
        left = anchor
    else:
        left = right.copy()
        left[: len(roll.field.model.flows)] = 0
    extra.status = "line_probes"
    for _ in range(RETRACT):
        mid = (left + right) / 2
        if np.array_equal(mid, left) or np.array_equal(mid, right):
            break
        before = len(extra.history)
        extra.evaluate(mid)
        if len(extra.history) > before and extra.history[-1].feasible:
            left = mid
        else:
            right = mid
    return extra


def _candidates(history: list[Point], previous: np.ndarray | None) -> list[Point]:
    """At most two distinct whole-trajectory checkpoints. Never use window scores."""
    out = []
    for pt in sorted((p for p in history if p.feasible), key=lambda p: p.loss):
        if previous is not None and np.array_equal(pt.theta, previous):
            continue
        if all(
            np.max(abs(pt.theta - x.theta) / (1 + abs(x.theta))) >= 1e-3 for x in out
        ):
            out.append(pt)
        if len(out) == CANDIDATES:
            break
    return out


def _better(proposed: dict, incumbent: dict) -> bool:
    """Prefer the original on a numerical tie. No endpoint with issues can win."""
    if proposed["issues"]:
        return False
    if incumbent["issues"]:
        return True
    tol = 128 * np.finfo(float).eps * max(1.0, incumbent["loss"])
    return proposed["loss"] < incumbent["loss"] - tol


def _attempt(
    field: integrate.Field,
    data: integrate.Data,
    start: int,
    base: dict,
    *,
    restart: bool,
) -> tuple[list[Point], dict]:
    p, low, high = fit.initialize(field, data, start)
    old = np.array(base["theta"]) if "theta" in base else None
    parts = integrate.TRAIN if restart else integrate.CHECK
    sim = integrate.Integrator(field, data.mesh, parts, tangent=True)
    stages = {}
    local_limit = WINDOW if restart else 0
    if restart:
        loc = Objective(field, data, windows(sim, data), local_limit)
        p = loc.solve(_alternative(field, data, start), low, high)
        stages["window"] = loc.work()
    elif old is not None:
        p = old
    roll = Objective(field, data, sim.run, LIMIT - local_limit - RETRACT)
    roll.solve(p, low, high)
    stages["full"] = roll.work()
    line = _retract(roll, old if not base["issues"] else None)
    stages["repair"] = line.work()
    pts = _candidates(roll.history + line.history, old)
    for checkpoint in pts:
        _bounds(checkpoint.theta, low, high)
    return pts, {"parts": parts, "stages": stages, "candidates": []}


def detailed(
    brief: Brief,
    data: integrate.Data,
    model: graph.Model,
    start: int,
    baseline: dict,
) -> tuple[dict, dict]:
    """Recover a single authenticated trial with all incremental work visible."""
    if type(start) is not int or start not in (0, 1):
        raise ValueError("Unknown start")
    charge(baseline)
    work = baseline["work"]
    if (
        work.keys() != ZERO.keys()
        or any(type(n) is not int or n < 0 for n in work.values())
        or work["unstable"] > work["rollout"] + work["local"]
    ):
        raise ValueError("Invalid base accounting")
    f = integrate.Field.build(brief, model)
    added = ZERO.copy()
    added["audits"] = verify(brief, data, f, baseline)
    if work["audits"] != added["audits"]:
        raise ValueError("Unexpected baseline audit count")
    details = {"added": added, "recheck": added["audits"], "from": "base"}
    chosen = baseline
    for label in ("continue", "restart"):
        points, record = _attempt(f, data, start, baseline, restart=label == "restart")
        details[label] = record
        for name, stage in record["stages"].items():
            added["local" if name == "window" else "rollout"] += stage["calls"]
            added["unstable"] += stage["unstable"]
        for i, pt in enumerate(points):
            candidate = assess(brief, data, f, pt.theta)
            added["audits"] += 2
            record["candidates"].append({"search_loss": pt.loss, "fit": candidate})
            if _better(candidate, chosen):
                chosen = candidate
                details["from"] = f"{label}/{i}"
    cumulative = {k: work[k] + added[k] for k in work}
    return chosen | {"work": cumulative}, details


def recover(
    brief: Brief, data: integrate.Data, model: graph.Model, start: int, baseline: dict
) -> dict:
    """Continue the same graph and preserve the original result format."""
    return detailed(brief, data, model, start, baseline)[0]


def train(brief: Brief, data: integrate.Data, model: graph.Model, start: int) -> dict:
    """Run the unchanged primary fit before both recovery attempts."""
    return recover(brief, data, model, start, fit.train(brief, data, model, start))
