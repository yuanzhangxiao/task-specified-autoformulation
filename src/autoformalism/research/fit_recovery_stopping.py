"""Evidence for stopping one objective, separate from admission and rank."""

from __future__ import annotations

import numpy as np

from autoformalism.research.rate_stopping import POLICY as TOL
from autoformalism.research.staged_fit_search import Search, weights


def close(a: float, b: float) -> bool:
    return bool(
        np.isfinite([a, b]).all()
        and min(a, b) >= 0
        and abs(a - b) <= TOL["relative_loss"] * min(a, b) + TOL["absolute_loss"]
    )


def matrix(e: Search, curves: list) -> np.ndarray:
    """Align the scored replay, including initial time, to its training events."""
    by_id = {c["trajectory_id"]: c for c in curves}
    if len(by_id) != len(curves) or by_id.keys() != {r.trajectory_id for r in e.rows}:
        raise ValueError("Unaligned training replay")
    blocks = []
    for r in e.rows:
        c = by_id[r.trajectory_id]
        if not np.array_equal(c["time"], r.time):
            raise ValueError("Unaligned training times")
        blocks.append(np.array([c["predicted"][n] for n in e.names]))
    y = np.concatenate(blocks, axis=1)
    if y.shape != e.obs.shape or not np.isfinite(y).all():
        raise ValueError("Invalid training prediction")
    return y


def score(e: Search, y: np.ndarray, search=None) -> float:
    """Re-evaluate the actual optimized loss, including time zero."""
    errors = (y - e.obs) / e.scale[:, None]
    if search is None:
        return float(np.mean((weights(e.rows, e.names, [], []) * errors) ** 2))
    flat = errors[..., None]
    ordinary = np.array([float(np.mean(search.residual(flat) ** 2))])
    return float(search.loss(flat, ordinary)[0])


def differences(e: Search, a: np.ndarray, b: np.ndarray, pairs: list) -> dict:
    """Compare waveforms, localized misses and mandatory on/off contrasts."""
    if (
        a.shape != e.obs.shape
        or b.shape != e.obs.shape
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Invalid predictions for agreement")
    delta = (a - b) / e.scale[:, None]
    cursor = 0
    worst = 0.0
    blocks = {}
    for r in e.rows:
        end = cursor + len(r.time)
        block = delta[:, cursor:end]
        blocks[r.trajectory_id] = block
        worst = max(worst, float(np.sqrt(np.mean(block[:, 1:] ** 2, axis=1)).max()))
        cursor = end
    shift = 0.0
    for p in pairs:
        if not p["mandatory"] or not p["informative"]:
            continue
        j = e.names.index(p["target"])
        diff = (blocks[p["on"]][j] - blocks[p["off"]][j]) * e.scale[j]
        row = next(r for r in e.rows if r.trajectory_id == p["on"])
        idx = list(row.time).index(p["peak_time"])
        shift = max(
            shift,
            float(abs(diff[idx] / p["observed"])),
            float(np.sqrt(np.mean(diff[p["start"] :] ** 2)) / p["rms"]),
        )
    return {
        "event_target_rms_sd": worst,
        "sample_sd": float(np.max(abs(delta))),
        "contrast_fraction": shift,
    }


def assess(e: Search, attempts: list[dict], pairs: list, scope: str) -> dict:
    """Budget stops, fallback points and shared starts cannot certify a solve."""
    reasons = []
    if (
        len(attempts) != 2
        or {a["start"] for a in attempts} != {0, 1}
        or len({a["seed_hash"] for a in attempts}) != 2
    ):
        reasons.append("distinct_starts_missing")
    if scope == "joint" and (
        any(not a.get("confirmed_from") for a in attempts)
        or len({a.get("confirmed_from") for a in attempts}) != 2
    ):
        reasons.append("ordinary_confirmation_missing")
    guards = set()
    for a in attempts:
        if a["stage"] != scope:
            raise ValueError("Incomparable objectives")
        if (
            a.get("stop") == "budget"
            or not a["success"]
            or not a["terminal_matches"]
            or a.get("terminal") is None
            or a["parameters"] != a["terminal"]
        ):
            reasons.append("terminal_unconfirmed")
        if "report" not in a:
            reasons.append("replay_failed")
            continue
        guards.update(a["violations"])
        if a["report"]["grid_gap"] > TOL["grid_sd"] or not close(
            a["loss"], a["coarse_loss"]
        ):
            reasons.append("grid_unresolved")
    drift = {}
    if len(attempts) == 2 and all("report" in a for a in attempts):
        left, right = attempts
        for metric in ("loss", "training_nmse"):
            if not close(left[metric], right[metric]):
                reasons.append(metric + "_disagreement")
        drift = differences(
            e, matrix(e, left["curves"]), matrix(e, right["curves"]), pairs
        )
        reasons.extend(k for k, v in drift.items() if v > TOL[k])

        def gate(a):
            r = a["report"]
            return (
                r["reasons"],
                r["contrasts"]["failures"],
                r["contrasts"]["unresolved"],
            )

        if gate(left) != gate(right):
            reasons.append("gate_disagreement")
    return {
        "scope": scope,
        "numerical_agreement": not reasons,
        "preserved": not guards
        and all("report" in a for a in attempts)
        and len(attempts) == 2,
        "reasons": sorted(set(reasons)),
        "violations": sorted(guards),
        "differences": drift,
    }


def advice(checks: dict, attempts: list[dict], settled: bool, info: dict) -> dict:
    """Distinguish a reason to pause one search from a certified local fit."""
    scope = "joint" if "joint" in checks else "pooled"
    check = checks[scope]
    group = [a for a in attempts if a["stage"] == scope]
    repeatable = (
        check["preserved"]
        and all(a.get("eligible") for a in group)
        and not (set(check["reasons"]) - {"terminal_unconfirmed"})
    )
    plateau = repeatable and all(
        (c := a.get("continuation"))
        and c["eligible"]
        and c["diagnostic_stop"] == "budget"
        and close(c["initial"], c["next"])
        for a in group
    )
    if settled:
        next_step = "stop" if info["status"] != "unresolved" else "check_sensitivity"
    elif "grid_unresolved" in check["reasons"] or any(
        a.get("stop") == "unqualified_terminal" for a in group
    ):
        next_step = "resolve_integration"
    elif plateau:
        next_step = "pause_same_search"
    elif not repeatable:
        next_step = "investigate_disagreement"
    else:
        next_step = "verify_termination"
    return {
        "scope": scope,
        "checkpoint_agreement": repeatable,
        "plateau": plateau,
        "next": next_step,
    }
