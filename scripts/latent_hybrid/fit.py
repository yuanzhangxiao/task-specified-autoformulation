"""Signed gain and time-scale fits in the complete evolving model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import numeric, placement
from scripts.protected_rehearsal import policy, shapes

from . import graph

EVALUATIONS = 36
FRACTIONS = (1.0, 0.5, 0.25)


def parameters(offer: dict, times: list[float]) -> tuple[np.ndarray, ...]:
    """Use a normalized trust region to keep the sign and the response horizon."""
    t = np.asarray(times)
    value, tau = offer["gain"], offer["tau"]
    if (
        len(t) < 2
        or t.ndim != 1
        or not (np.isfinite(t).all() and (np.diff(t) > 0).all())
        or not 0 < t[0] <= tau <= t[-1]
        or not np.isfinite(value)
        or np.sign(value) != offer["link"][2]
        or not value
    ):
        raise ValueError("Invalid initialization")
    span = np.log(t[-1] / t[0])
    scales = np.array([3 * abs(value), span])
    lo, hi = (-1 / 3, 1) if value > 0 else (-1, 1 / 3)
    lower = np.array([lo, np.log(t[0] / tau) / span])
    upper = np.array([hi, np.log(t[-1] / tau) / span])
    return scales, lower, upper


def optimize(study: shapes.Study, offer: dict, times: list[float], parts: int) -> dict:
    """Refine exactly two parameters. Never use observations as forcing signals."""
    scales, lo, hi = parameters(offer, times)
    law = study.team.law
    engine = numeric.Engine(law, parts, law.free, scales)
    weight = placement._layout(study.rows, law, study.sd, [])[0] / np.sqrt(
        len(study.rows)
    )
    truth = np.vstack(study.observations)
    previous = None
    result = None
    best = np.inf
    position = np.zeros(2)

    def evaluate(z):
        nonlocal previous, result, best, position
        if previous is None or not np.array_equal(z, previous):
            y, jac = engine(z)
            r = ((y - truth) * weight).ravel()
            g = (jac * weight[:, :, None]).reshape(-1, 2)
            loss = float(r @ r)
            if not np.isfinite(loss) or not np.isfinite(g).all():
                raise ArithmeticError("Unstable evaluation")
            if loss < best:
                best = loss
                position = np.copy(z)
            result = (r, g)
            previous = np.copy(z)
        return result

    try:
        status = least_squares(
            lambda z: evaluate(z)[0],
            np.clip(position, lo + 1e-3, hi - 1e-3),
            jac=lambda z: evaluate(z)[1],
            bounds=(lo, hi),
            max_nfev=EVALUATIONS,
            x_scale="jac",
            gtol=1e-11,
        ).status
    except (ArithmeticError, np.linalg.LinAlgError):
        status = -1
    if engine.calls > EVALUATIONS:
        raise ValueError("Exceeded optimizer allowance")
    gain, log_tau = law.point[-2:] + scales * position
    active = np.isfinite(best) and gain * offer["link"][2] > 1e-8 * abs(offer["gain"])
    return {
        "gain": float(gain),
        "tau": float(np.exp(log_tau)),
        "calls": engine.calls,
        "auxiliary_integrations": engine.forward.calls if engine.forward else 0,
        "status": int(status),
        "fit_nmse": float(best) if np.isfinite(best) else None,
        "active": bool(active),
    }


def evaluate(
    study: shapes.Study,
    proof: dict,
    model: dict,
    grid: dict,
    original: dict,
    offer: dict,
    times: list[float],
) -> dict:
    """Return each attempted step, including every reason for rejecting it."""
    graph.declaration(study.record, proof, graph.Link(*offer["link"]))
    team = graph.extend(study.team, model, [inputs(r) for r in study.rows], offer)
    extra = replace(study, team=team)
    optimum = optimize(extra, offer, times, grid["fit"])
    attempts = []
    if optimum["active"]:
        for fraction in FRACTIONS:
            point = team.initial()
            point["point"][-2:] = [
                fraction * optimum["gain"],
                float(np.log(optimum["tau"])),
            ]
            check = extra.review(point, grid)
            issues = policy.guard(check, [{"review": original}])
            report = check.get("report")
            attempts.append(
                {
                    "gain": point["point"][-2],
                    "tau": optimum["tau"],
                    "fraction": fraction,
                    "issues": issues,
                    "problems": check["problems"],
                    "integrations": check["integrations"],
                    "executable": bool(report and not check["problems"]),
                    "nmse": report["nmse"] if report else None,
                    "per_target": report["per_target"] if report else None,
                    "features": shapes.counts(report) if report else None,
                    "grid_gap": check.get("gap"),
                    "check_nmse": check.get("check_nmse"),
                }
            )
    return {"offer": offer, "optimum": optimum, "checks": attempts}
