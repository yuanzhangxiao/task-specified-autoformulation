"""One parameter fewer, original physical rollout and bounded search allowance."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from scripts.feedback_paths import integrate
from scripts.feedback_paths.public import Brief
from scripts.process_evidence import coordinates, loss, optimize

from .control import Stationary


def kernel(rule: Stationary, run: Callable) -> Callable:
    """Differentiate the actual discrete trajectory including the rate restriction."""

    def rollout(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta, transform = rule.expand(q)
        y, jac = run(theta)
        return y, jac @ transform

    return rollout


def _solve(rule: Stationary, solver: loss.Fit, initial: np.ndarray) -> None:
    """Match the native retry, without inadvertently shrinking a width."""
    lo, hi = rule.spec.bounds()[:, 1:]
    gap = np.minimum(1e-9 * (1 + hi - lo), 0.25 * (hi - lo))
    q = rule.reduce(initial)
    for _ in range(min(7, solver.budget)):
        q = np.clip(q, lo + gap, hi - gap)
        solver.evaluate(q)
        if solver.points:
            # The shared least-squares implementation reuses the cached first call.
            solver.solve(q, lo, hi)
            return
        theta, _ = rule.expand(q)
        theta[1:3] *= 0.25
        theta[1] = max(theta[1], lo[0])
        q = rule.reduce(theta)
    solver.status = "unstable"


def audit(
    b: Brief, data: integrate.Data, option: dict, pairs: list[dict], theta: np.ndarray
) -> dict:
    """Use the original numerical, path and activity screens and both grids."""
    spec = coordinates.Link.restore(b, option["readout"])
    report = optimize.audit_link(b, data, spec, theta)
    if not report["issues"]:
        y = optimize.trajectory(b, data, option, theta)
        main, landmark = optimize.score(data, y, pairs)
        if not np.isclose(main, report["loss"], rtol=1.0e-10, atol=1.0e-13):
            raise ArithmeticError("Inconsistent training replay")
        report.update(landmark=landmark, objective=main + landmark)
    return report


def choose(trials: list[dict]) -> dict:
    """Retain the native within-slot ordering, even for a failed attempt."""
    viable = [r for r in trials if not r["issues"]]
    if viable:
        return min(viable, key=lambda r: r["objective"])
    return trials[0] if trials else {"issues": ["no feasible trajectory"]}


def attempt(
    b: Brief,
    data: integrate.Data,
    option: dict,
    pairs: list[dict],
    rule: Stationary,
    *,
    budget: int = loss.LIMIT,
) -> dict:
    """Fit once from the registered start with the implied rate."""
    if type(budget) is not int or not 1 <= budget <= loss.LIMIT:
        raise ValueError("Invalid call limit")
    if (
        type(option["start"]) is not int
        or option["start"] not in (0, 1)
        or "model" in option
        or "readout" not in option
        or coordinates.Link.restore(b, option["readout"]) != rule.spec
        or data.mesh.domains != (rule.domain,)
        or option["focus"] is not bool(pairs)
    ):
        raise ValueError("Mismatched observation slot")
    sim = coordinates.Solver(b, rule.spec, data.mesh, integrate.CHECK, tangent=True)
    solver = loss.Fit(data, None, kernel(rule, sim.run), pairs, budget)
    initial = np.asarray(option["initial"], dtype=float)
    _solve(rule, solver, initial)
    trials = []
    checked = []
    for pt in sorted((x for x in solver.points if x.feasible), key=lambda x: x.loss):
        theta, _ = rule.expand(pt.theta)
        if any(
            np.max(abs(theta - other) / (1 + abs(other))) < 1e-5 for other in checked
        ):
            continue
        checked.append(theta)
        trials.append(audit(b, data, option, pairs, theta))
        if len(checked) == 2:
            break
    count = len(trials) + sum(not r["issues"] for r in trials)
    return {
        "option": option,
        "projected": rule.expand(rule.reduce(initial))[0].tolist(),
        "result": choose(trials),
        "diagnostic": {
            "budget": budget,
            "calls": solver.calls,
            "work": {"whole": solver.log()},
            "trials": trials,
            "audit_integrations": 2 * count,
        },
    }
