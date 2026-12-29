"""Deployment and audit of the sealed, functional revision policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _source_identity
from scripts.feedback_paths import fit, integrate, issue
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.independent_verifier import training
from scripts.joint_construction import deploy
from scripts.model_discovery import forecast, inputs
from scripts.process_evidence import coordinates
from scripts.verification_feedback import revise

from . import field, runner


def load(packet: Path, root: Path, pin: str):
    value = ids.read(root / "result.json", pin)
    plan = ids.read(root / "plan.json", value["plan"])
    t = training.receive(packet)
    if (
        value["kind"] != runner.KIND
        or plan["code"] != runner.sources()
        or plan["source"] != _source_identity()
        or value["inputs"]["training"] != inputs.files(packet)
        or plan["config"]
        != {
            "kind": runner.KIND,
            "mode": value["mode"],
            "profile": value["profile"],
            "original": value["parent"],
            "identity": value["inputs"],
        }
        or value["packet"] != packet.name
        or value["keys"] != t.brief.keys
        or value["settings"] != locks.plain(t.data.info)
    ):
        raise ValueError(
            "Different training packet, settings or expansion implementation"
        )
    return t, value


def _simulate(t, winner, q):
    b = t.brief
    issue.schedule_only(b, [q])
    result = winner["result"]
    if result["issues"]:
        raise ValueError("Unqualified equation")
    if "readout" in winner:
        original = {"option": {"readout": winner["readout"]}, "result": result}
        return coordinates.simulate(b, t.data.info, original, q)
    extra = winner["addition"]
    f = field.build(b, winner["model"], extra)
    p = np.asarray(result["theta"], float)
    lo, hi = field.bounds(f, t.data, extra is not None)
    if (
        p.shape != lo.shape
        or not np.isfinite(p).all()
        or (p < lo).any()
        or (p > hi).any()
    ):
        raise ValueError("Coefficient vector outside the admitted domain")
    mesh = integrate.Mesh.build(b, t.data.info, [q])
    x, status = fit.check(f, mesh, p)
    if status["issues"]:
        return None, status
    (curve,) = mesh.outputs(x, [q], b.task.names("targets"))
    return curve, status


def answer(t, value, q):
    """Use the trained transformation even far outside its training range."""
    winner = value["selected"]
    key = "none"
    if winner is None:
        issues = ["no eligible training fit"]
    else:
        key = "fit-" + ids.content_hash(winner)
        try:
            curve, receipt = _simulate(t, winner, q)
            issues = receipt["issues"]
            if not issues:
                issues = deploy.check(t.brief, q, curve)
        except (ArithmeticError, RuntimeError) as exc:
            issues = ["integration_failed_" + type(exc).__name__]
    if issues:
        curve = deploy.constant(q, t.brief)
    return {
        "selected": key,
        "served": "persistence" if issues else key,
        "issues": issues,
        "supported": bool(value["supported"] and not issues),
        "curve": {"time": q["time"], "targets": curve, "fallback": bool(issues)},
    }


def forecast_command(args):
    if args.dest.is_symlink() or any(
        args.dest.resolve().is_relative_to(p.resolve())
        for p in (args.root, args.packet)
    ):
        raise ValueError("Use a separate prediction directory")
    t, value = load(args.packet, args.root, args.pin)
    request = read_json(args.schedules)
    inputs_by_slot = forecast.validate(t.brief, value["packet"], request)
    with _lock(args.dest):
        answers = {
            s: {
                "design": ids.content_hash(inputs_by_slot[s]),
                "forecast": answer(t, value, inputs_by_slot[s]),
            }
            for s in sorted(inputs_by_slot, reverse=args.verify)
        }
        tag = revise.record(
            args.dest,
            "forecasts",
            {
                "model": args.pin,
                "questions": ids.content_hash(request),
                "responses": answers,
                "runtime": ids.sha(Path(__file__)),
            },
            args.verify,
        )
        return {"forecasts": tag}


def review_command(args):
    if args.audit or args.limits:
        raise ValueError("The new equation has no certified sensor mapping")
    t, value = load(args.packet, args.root, args.pin)
    info = ids.read(args.root / "interpretation.json", args.interpretation)
    if info[ids.DIGEST] != ids.content_hash(
        locks.plain(runner.explain(t.brief, value))
    ):
        raise ValueError("Different explanation")
    return info
