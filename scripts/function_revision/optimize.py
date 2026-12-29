"""One capped curve fit with an unchanged preparation and two-grid admission."""

from __future__ import annotations

import numpy as np

from scripts.feedback_paths import integrate
from scripts.joint_fitting import recovery
from scripts.process_evidence import loss

from . import field, screen

LIMIT = loss.LIMIT
AUDITS = 2
FAILURES = (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError)


def progress(points: list, termination: str) -> dict:
    """Defer escalation if a capped run is still making material progress."""
    values = [pt.loss for pt in points if pt.feasible and np.isfinite(pt.loss)]
    before = min(values[: max(1, 3 * len(values) // 4)], default=None)
    best = min(values, default=None)
    moving = before is not None and before - best > screen.margin(before)
    stable = bool(values) and (
        termination in {"trf_1", "trf_2", "trf_3", "trf_4"}
        or (termination == "trf_0" and len(values) >= 4 and not moving)
    )
    return {
        "previous_best": before,
        "best": best,
        "stable": stable,
        "recent_material_progress": moving,
    }


def _shortlist(points):
    seen = set()
    for pt in sorted(points, key=lambda pt: pt.loss):
        key = tuple(pt.theta)
        if pt.feasible and np.isfinite(pt.loss) and key not in seen:
            seen.add(key)
            yield pt.theta
        if len(seen) >= AUDITS:
            break


def run(
    brief, data: integrate.Data, model: dict, theta: list, addition: dict | None
) -> dict:
    """All slots start from the same reviewed graph, with zero optional gain."""
    f = field.build(brief, model, addition)
    start = np.asarray(theta + ([0.0] if addition is not None else []), float)
    lo, hi = field.bounds(f, data, addition is not None)
    if (
        start.shape != lo.shape
        or not np.isfinite(start).all()
        or (start < lo).any()
        or (start > hi).any()
    ):
        raise ValueError("Outside inherited parameter bounds")
    solve = integrate.Integrator(f, data.mesh, integrate.CHECK, tangent=True)
    job = loss.Fit(data, f, solve.run, [], LIMIT)
    try:
        job.solve(start, lo, hi)
    except FAILURES as exc:
        job.status = type(exc).__name__
    audits = []
    for point in _shortlist(job.points):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result = recovery.assess(brief, data, f, point)
        except FAILURES as exc:
            result = {"issues": [type(exc).__name__], "theta": point.tolist()}
        audits.append(result)
    accepted = [a for a in audits if not a["issues"]]
    leader = min(accepted, key=lambda a: a["loss"], default=None)
    return {
        "addition": addition,
        "work": job.log() | {"audits": len(audits)},
        "progress": progress(job.points, job.status),
        "audits": audits,
        "result": leader,
    }
