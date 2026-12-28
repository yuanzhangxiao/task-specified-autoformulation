"""Predict complete trajectories without access to future target observations."""

from __future__ import annotations

import math
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import issue
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.independent_verifier import training
from scripts.joint_construction import deploy
from scripts.process_evidence import coordinates
from scripts.verification_feedback import revise

from . import inputs, pipeline


def model(packet: Path, root: Path, pin: str) -> tuple[training.Training, dict]:
    """A caller supplies the external commitment made before the new schedules."""
    result = ids.read(root / "result.json", pin)
    plan = ids.read(root / "plan.json", result["plan"])
    t = training.receive(packet)
    if (
        plan["code"] != pipeline.sources()
        or result["packet"] != packet.name
        or result["inputs"]["training"] != inputs.files(packet)
        or result["keys"] != t.brief.keys
        or result["settings"] != locks.plain(t.data.info)
    ):
        raise ValueError("Different training packet, settings or code")
    return t, result


def validate(b: Brief, packet: str, request: dict) -> dict:
    """Any positive event count. Validate the whole batch before integration."""
    ids.exact(request, {"packet", "batch"})
    if (
        request["packet"] != packet
        or not isinstance(request["batch"], list)
        or not request["batch"]
    ):
        raise ValueError("Need matched nonempty schedules")
    out = {}
    for row in request["batch"]:
        ids.exact(row, {"slot", "schedule"})
        slot, q = row["slot"], row["schedule"]
        if not isinstance(slot, str) or not slot.strip() or slot in out:
            raise ValueError("Expected distinct nonempty slots")
        ids.exact(q, {"time", "initial", "inputs", "auxiliaries", "covariates"})
        if any(not isinstance(q[k], dict) for k in q if k != "time"):
            raise ValueError("Expected named signals")
        vectors = [q["time"], *q["inputs"].values(), *q["auxiliaries"].values()]
        if any(not isinstance(v, list) for v in vectors) or any(
            type(x) not in (int, float) or not math.isfinite(x)
            for v in [*vectors, q["initial"].values(), q["covariates"].values()]
            for x in v
        ):
            raise ValueError("Non-numeric or nonfinite signal")
        issue.schedule_only(b, [q])
        deploy.constant(q, b)
        out[slot] = q
    return out


def answer(b: Brief, result: dict, q: dict, label: str) -> dict:
    """Expose warnings on every fallback. Never transfer scientific support to it."""
    if result["primary"] is None:
        key, issues, curve, support = "none", ["no eligible training fit"], None, False
    else:
        decision = result["strategies"][label]
        row = decision["selected"][decision["forecast"]]
        fit = row["fit"]
        key = "fit-" + ids.content_hash(fit)
        simulate = (
            coordinates.simulate if "readout" in fit["option"] else issue.simulate
        )
        curve, status = simulate(b, result["settings"], fit, q)
        issues = status["issues"]
        if (curve is None) != bool(issues):
            raise ValueError("Fit returned an inconsistent curve")
        if curve is not None:
            issues = deploy.check(b, q, curve)
        support = bool(row["endorsed"] and not issues)
    if issues:
        curve = deploy.constant(q, b)
    return {
        "selected": key,
        "served": "persistence" if issues else key,
        "issues": issues,
        "supported": support,
        "curve": {"time": q["time"], "targets": curve, "fallback": bool(issues)},
    }


def issue_batch(
    b: Brief, result: dict, request: dict, *, reverse: bool = False
) -> dict:
    batch = validate(b, result["packet"], request)
    label = result["primary"] or pipeline.MAIN
    return {
        k: {
            "design": ids.content_hash(batch[k]),
            "forecast": answer(b, result, batch[k], label),
        }
        for k in sorted(batch, reverse=reverse)
    }


def run(
    packet: Path,
    root: Path,
    pin: str,
    schedules: Path,
    dest: Path,
    *,
    verify: bool = False,
) -> str:
    """Issue the primary policy. Development study controls use a separate adapter."""
    if dest.is_symlink() or any(
        dest.resolve().is_relative_to(p.resolve()) for p in (root, packet)
    ):
        raise ValueError("Use a separate prediction directory")
    t, result = model(packet, root, pin)
    request = read_json(schedules)
    with _lock(dest):
        replies = issue_batch(t.brief, result, request, reverse=verify)
        return revise.record(
            dest,
            "forecasts",
            {
                "model": pin,
                "questions": ids.content_hash(request),
                "responses": replies,
                "runtime": ids.sha(Path(__file__)),
            },
            verify,
        )
