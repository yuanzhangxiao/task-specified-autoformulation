"""Re-evaluate a window search with free rollouts and all frozen comparisons."""

from __future__ import annotations

import numpy as np

from autoformalism.research import feedback_paths, feedback_windows
from autoformalism.research.feedback_limits import Limits
from scripts import continue_guarded_response as release
from scripts import focus_feedback_routes as local
from scripts import protected_response as recovery
from scripts import refit_feedback as solver


def matched(evidence: dict, selection: dict) -> dict:
    """Match the original intervention, even if the largest residual moves."""
    (entry,) = [
        item
        for item in evidence["pairs"]
        if all(
            item["pair"][k] == selection[k] for k in ("driver", "on", "off", "start")
        )
        and item["pair"]["target"] == selection["primary"]
    ]
    return entry


def paths(packet: dict, evidence: dict) -> dict:
    """Probe the original graph. None of the altered curves enters optimization."""
    sel = evidence["selection"]
    return feedback_paths.assess(
        packet["spec"],
        packet["fit"],
        packet["train"],
        matched(evidence, sel)["pair"],
        sel["target"],
        contract=packet["contract"],
    )


def _audit(e, packet: dict, limits: Limits, focus: dict, result: dict) -> dict:
    shot = result["shot"]
    params = shot["parameters"]
    row = {
        **result,
        "start": int(result["start"] != "locked"),
        "objective": shot["feature_mse"],
        "terminal_matches": shot["terminal_matches"],
    }
    point = {"parameters": params}
    replay = e.replay(point)
    if not replay:
        return row | {
            "violations": point.get("replay_reasons") or ["no usable checkpoint"]
        }
    trial = release.fit._describe(e, *replay)
    curves = replay[1]["curves"]
    shape = release.response_shape.assess(trial, curves)
    trial["response_shape"] = shape
    interval = release.guarded_fit.check(e, params)
    prior = packet["restricted"]
    lost = release._losses(prior, trial) + interval["reasons"] + trial["reasons"]
    lost.extend(
        "parent/" + k
        for k in release.fit_protection.violations(packet["original"], trial)
    )
    effects = release.guards.losses(e, prior, trial)
    if shape["status"] != "adequate":
        lost.append("required response")
    for key, bound in release.guards.bounds(e, prior).items():
        if params[key] * bound["sign"] < bound["minimum"]:
            lost.append("direction/" + key)
    comparison = limits.compare(curves)
    checks = feedback_windows.assess(trial, curves, e.scales, train=packet["train"])
    if "coordinates" in result:
        if local.coordinates(e, focus) != result["coordinates"] or any(
            value != packet["fit"]["parameters"][k]
            for k, value in params.items()
            if k not in result["coordinates"]
        ):
            raise ValueError("Unsupported coordinate change")
        base = {r["trajectory_id"]: r["predicted"] for r in packet["curves"]}
        if any(
            not np.array_equal(r["predicted"][k], base[r["trajectory_id"]][k])
            for r in curves
            if r["trajectory_id"] != focus["on"]
            for k in e.names
        ):
            lost.append("changed unexposed trajectories")
    violations = sorted(set(lost + effects))
    return row | {
        "interval": interval,
        "training_nmse": trial["nmse"],
        "report": {
            k: trial[k] for k in ("response_shape", "fit", "per_target", "grid_gap")
        },
        "score": comparison["fraction"] ** 2,
        "response": matched(checks, focus),
        "effects": recovery._effects(e, prior, trial) if not effects else [],
        "prior_violations": violations,
        "limits": comparison,
        "violations": violations
        + [k for k in comparison["violations"] if local.protect(result["arm"], k)],
    }


def inspect(packet: dict, evidence: dict, results: list[dict]) -> dict:
    """A converged solver, a replayable checkpoint and an improvement are distinct."""
    e = solver.engine_for(packet)
    limits = Limits(e, evidence, packet["curves"])
    narrow = "coordinates" in results[0]
    required = local.arms(e.names) if narrow else solver.ARMS
    starts = ("locked", "reduced") if narrow else solver.STARTS
    if len(results) != len(starts) * len(required):
        raise ValueError("Missing or duplicate attempts")
    arms = {}
    for arm in required:
        items = [r for r in results if r["arm"] == arm]
        if [r["start"] for r in items] != list(starts) or any(
            (not narrow and r["initial"] != solver.start_for(packet, r["start"]))
            or r["steps"] != e.substeps
            or r["budget"] != items[0]["budget"]
            for r in items
        ):
            raise ValueError("Mismatched refit attempts")
        rows = [_audit(e, packet, limits, evidence["selection"], r) for r in items]
        arms[arm] = {
            "agreement": recovery._agreed(rows, items[0]["budget"]),
            "attempts": rows,
        }
    return arms
