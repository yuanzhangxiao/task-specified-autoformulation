"""Paired objectives, identical coefficient boxes and independent admission."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts import orion_coupled_fit, orion_feature_fit
from scripts.coupled_revision import numeric, placement, system, trial
from scripts.protected_rehearsal import policy, wiring

from . import features

MODES = ("refit", "term", "route")
OBJECTIVES = ("shape", "ordinary")


def coordinates(study, anchor, group, mode):
    """Append new gains at zero and preserve the starting fit in every arm."""
    team, model = study.team, anchor["model"]
    n = len(team.law.point)
    ranked = list(group["coords"])
    prior = anchor.get("route")
    radii = team.ranges(model)
    for j in range(n, len(radii)):
        x = abs(model["point"][j])
        radii[j] = min(0.35 * x, radii[j], max(0.0, 4 * radii[j] - x))
    if isinstance(team, wiring.Extended) and prior["kind"] != "direct":
        radii[n - 1] = min(radii[n - 1], max(0.0, 50 - abs(model["point"][n - 1])))
    if mode == "term":
        term = group["term"]["term"]
        model = {
            "terms": [*model["terms"], term],
            "point": [*model["point"], 0.0],
        }
        ranked.insert(0, len(radii))
        radii = np.r_[radii, term["radius"]]
    elif mode == "route":
        if prior is not None:
            raise ValueError("Would add a second route")
        offer = group["route"]
        prior = offer["route"]
        requests = [inputs(r) for r in study.rows]
        model = wiring.convert(team.law, model, prior["kind"], offer["start"])
        team = wiring.extend(team, requests, prior, offer["start"])
        add = len(offer["start"])
        ranked = list(range(n, n + add)) + [j + (j >= n) * add for j in ranked]
        radii = np.r_[radii[:n], offer["radii"], radii[n:]]
    elif mode != "refit":
        raise ValueError("Unrecognized fit mode")
    coords = [i for i in ranked if radii[i] > 0][: placement.BLOCK + 1]
    return replace(study, team=team), model, prior, coords, radii[coords]


def replay(study, model, grid):
    """The usual domain, support, integration and initial-value audits plus shape."""
    check = study.review(model, grid)
    if "report" not in check:
        return check, None
    coarse = numeric.replay(study.team, model, grid["check"])
    check["integrations"] += 1
    return check, study.report(model, coarse)


def attempt(study, grid, parent, references, coarse, group, mode, objective, tag):
    """Keep a complete audit trail. An infeasible trial never replaces a parent."""
    if objective not in OBJECTIVES:
        raise ValueError("Unknown fitting objective")
    local, start, route, coords, radii = coordinates(study, parent, group, mode)
    result = {
        "tag": tag,
        "mode": mode,
        "objective": objective,
        "coords": coords,
        "steps": radii.tolist(),
        "calls": 0,
        "extra": 0,
        "integrations": 0,
        "audits": [],
    }
    if not coords:
        return result | {"stop": "no_adjustable_parameters"}
    law = numeric.bundle(local.team, start)
    engine = numeric.Engine(law, grid["fit"], coords, radii)
    if objective == "shape":
        fit = orion_feature_fit.solve(
            local.rows,
            law.targets,
            engine,
            focus=group["focus"],
            references=references,
            limit=trial.LIMIT,
        )
    else:
        fit = orion_coupled_fit.solve(
            local.rows, law.targets, engine, slot=0, limit=trial.LIMIT
        )
    if not (
        0 <= fit["calls"] == engine.calls <= trial.LIMIT
        and len(fit["checkpoints"]) <= 3
    ):
        raise ValueError("Unverified solver budget")
    result.update(
        calls=fit["calls"],
        extra=engine.forward.calls if engine.forward else 0,
        stop=fit["diagnostics"]["stop"],
        diagnostics=fit["diagnostics"],
    )
    for i, z in enumerate(fit["checkpoints"]):
        model = system.shift(start, coords, radii, z)
        check, secondary = replay(local, model, grid)
        result["integrations"] += check["integrations"]
        item = features.audit(group, references, check, coarse, secondary)
        rule = {
            "choice": f"{tag}-audit{i}",
            "model": model,
            "route": route,
            "target": (
                law.targets[group["output"]] if mode == "route" else parent["target"]
            ),
            "parts": grid["fine"],
        }
        result["audits"].append(
            item
            | {
                "rule": rule,
                "z": z,
                "nmse": check.get("report", {}).get("nmse"),
                "cost": list(policy.cost(rule)),
            }
        )
    return result
