"""Confirm coupled training refits by replaying both terminals on the full graph."""

from __future__ import annotations

import hashlib
from math import isclose, isfinite
from pathlib import Path

from autoformalism.research import coupled_metrics, paired_levels
from autoformalism.staged_topology import content_hash
from scripts import check_feedback_probes as review
from scripts import (
    compensating_paths,
    coupled_refit,
    load_coupled_fit,
    protected_response,
)
from scripts import continue_guarded_response as release
from scripts.run_public_cstr_discovery import checkpoint


def _validate(shot, keys, budget, initial, start):
    """A changed inactive coordinate invalidates the comparison, even at a start."""
    if (
        shot["keys"] != keys
        or shot["start"] != start
        or shot["budget"] != budget
        or not 0 < shot["calls"] <= budget
        or (not start and shot["initial"] != initial)
        or (
            shot["terminal_matches"]
            and (
                not shot["success"]
                or shot["terminal"] is None
                or shot["terminal"] != shot["parameters"]
            )
        )
    ):
        raise ValueError("Mismatched block, start, budget or terminal")
    for params in (shot["initial"], shot["parameters"], shot["terminal"]):
        if params is None:
            continue
        if params.keys() != initial.keys() or any(
            not isfinite(v)
            or (k not in keys and v != initial[k])
            or abs(v - initial[k]) > max(0.1, abs(initial[k])) * (1 + 1e-10)
            for k, v in params.items()
        ):
            raise ValueError("Coordinate moved outside selected block or box")


def _preserve(e, packet, original, trial) -> list[str]:
    """Intersect all ancestor limits. No new budget for each successive fit."""
    lost = release.fit_protection.violations(packet["original"], trial)
    refs = [packet["restricted"], original["report"]]
    if "expanded_sha256" in packet:
        refs.append(packet["report"])
        if not load_coupled_fit._within_bounds(
            e,
            packet["expanded_route"],
            original["fit"]["parameters"],
            trial["fit"]["parameters"],
        ):
            lost.append("expanded coordinate bounds")
    for ref in refs:
        lost.extend(release._losses(ref, trial))
        lost.extend(release.guards.losses(e, ref, trial))
    for key, bound in release.guards.bounds(e, packet["restricted"]).items():
        if trial["fit"]["parameters"][key] * bound["sign"] < bound["minimum"]:
            lost.append("direction/" + key)
    return lost


def _compare(e, curves, trial, limits, refs, evidence, goal) -> tuple[dict, list[str]]:
    """Check both references, primary peak, phases, individual and paired errors."""
    lost = []
    relaxed = []
    for ref, limit in zip(refs, limits, strict=True):
        checks = limit.compare(curves)
        for k in checks["violations"]:
            if coupled_refit.protect(goal, k, evidence):
                lost.append(k)
            else:
                relaxed.append(k)
        if (checks["window_rmse"] / limit.scale) ** 2 > (
            limit.compare(ref["curves"])["window_rmse"] / limit.scale
        ) ** 2 + coupled_refit.EPS:
            lost.append("window")
        source, after = map(release._phase_pairs, (ref["report"], trial))
        for entry in evidence["pairs"]:
            pair = entry["pair"]
            identity = tuple(
                pair[k] for k in ("on", "off", "target", "driver", "start")
            )
            if (
                after[identity]["phase_errors"]["peak"]["rmse"] ** 2
                > source[identity]["phase_errors"]["peak"]["rmse"] ** 2
                + coupled_refit.EPS
            ):
                lost.append("primary_peak/" + pair["target"])
            lost.extend(
                "response/" + n
                for n in compensating_paths.collateral(
                    paired_levels.assess(ref["curves"], pair),
                    paired_levels.assess(curves, pair),
                    e.scales,
                )
            )
    return {
        "window_rmse": checks["window_rmse"],
        "allowance_used": sorted(set(relaxed)),
    }, lost


def _audit(
    e, packet, original, evidence, limits, goal, shot, *, focus: str | None = None
) -> dict:
    row = {
        "start": shot["start"],
        "shot": shot,
        "initial": shot["initial"],
        "objective": shot["objective"],
        "terminal_matches": shot["terminal_matches"],
    }
    params = shot["parameters"]
    point = {"parameters": params}
    replay = e.replay(point)
    if not replay:
        return row | {
            "violations": point.get("replay_reasons") or ["no feasible replay"]
        }
    curves = replay[1]["curves"]
    trial = release.fit._describe(e, *replay)
    shape = release.response_shape.assess(trial, curves)
    trial["response_shape"] = shape
    interval = release.guarded_fit.check(e, params)
    lost = (
        interval["reasons"] + trial["reasons"] + _preserve(e, packet, original, trial)
    )
    if shape["status"] != "adequate":
        lost.append("required response unresolved")
    pair = review.matched(evidence, evidence["selection"])["pair"]
    stats = coupled_metrics.assess(packet["train"], curves, e.scales, pair)
    checks, issues = _compare(
        e, curves, trial, limits, [original, packet], evidence, goal
    )
    score = (
        (checks["window_rmse"] / (limits[1].scale * limits[1].unit)) ** 2
        if goal == "window"
        else stats["unexposed_nmse"]
    )
    if focus is not None:
        score = stats["unexposed"][focus]["nmse"]
    if not isclose(score, shot["objective"], abs_tol=1e-11, rel_tol=1e-8):
        lost.append("objective replay mismatch")
    return (
        row
        | checks
        | {
            "score": score,
            "metrics": stats,
            "training_nmse": trial["nmse"],
            "interval": interval,
            "report": {
                k: trial[k] for k in ("response_shape", "fit", "per_target", "grid_gap")
            },
            "violations": sorted(set(lost + issues)),
        }
    )


def inspect(job) -> dict:
    """Checkpoint checks separately so a solver stop can never imply agreement."""
    folder, pin, packet, original, evidence, goal, arm, keys, budget, shots = job
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def verify():
        e = coupled_refit.refit_feedback.engine_for(packet)
        limits = coupled_refit.anchors(
            e, evidence, original["curves"], packet["curves"]
        )
        if len(shots) != 2:
            raise ValueError("Expected two starts")
        rows = []
        for start, shot in enumerate(shots):
            _validate(shot, keys, budget, packet["fit"]["parameters"], start)
            rows.append(_audit(e, packet, original, evidence, limits, goal, shot))
        return {
            "arm": arm,
            "goal": goal,
            "agreement": protected_response._agreed(rows, budget),
            "attempts": rows,
        }

    key = content_hash([digest, pin, goal, arm, keys, budget, shots])
    return checkpoint(folder, f"{goal}-{arm}-replay", key, verify)
