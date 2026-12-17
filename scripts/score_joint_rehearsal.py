"""Verify all locked decisions, then assess omitted training events exactly once."""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    audit_integrated_contrasts,
    explain_integrated_decision,
    joint_forecast_score,
    run_joint_rehearsal,
)

engine = run_joint_rehearsal.engine


def _verify_fold(directory, expected, implementation, case, omitted, *, guarded=False):
    """A training decision must use exactly the intended complement and budget."""
    plan = sealed_read(directory / "plan.json")
    decision = sealed_read(directory / "decision.json")
    policy = run_joint_rehearsal.POLICY
    fit_policy = engine._policy(
        policy["parents"], policy["calls"], joint=True, guarded=guarded
    )
    if (
        plan["input"] != case
        or plan["input"]["omitted"] != sorted(omitted)
        or plan["code"] != implementation
        or plan["policy"] != fit_policy
        or fit_policy["retry_calls_per_start"] != policy["retry_ceiling"]
        or plan["artifact_sha256"] != decision["plan"]
        or decision["artifact_sha256"] != expected
        or not decision["training_only"]
        or decision["specification_changed"]
    ):
        raise ValueError("Wrong fold, training policy or decision")
    interpretation = explain_integrated_decision.explain(directory)
    if interpretation["decision"] != expected:
        raise ValueError("Decision changed during verification")
    if decision["status"] == "selected":
        model = sealed_read(directory / "model.json")
        if model["artifact_sha256"] != decision["model"]:
            raise ValueError("Mismatched forecast export")
    elif (directory / "model.json").exists():
        raise ValueError("Abstention cannot export a fitted model")
    return decision, interpretation


def _verify(root: Path, tasks: tuple[str, ...]):
    plan = sealed_read(root / "plan.json")
    completed = sealed_read(root / "completed.json")
    guarded = plan["policy"].get("guarded") is True
    if completed["plan"] != plan["artifact_sha256"] or plan[
        "artifact_sha256"
    ] != content_hash(run_joint_rehearsal.plan(tasks, guarded=guarded)):
        raise ValueError("Wrong or stale rehearsal manifest")
    expected = {f"{t}/{f}" for t, c in plan["cases"].items() for f in c["splits"]}
    if expected != completed["decisions"].keys():
        raise ValueError("Incomplete experiment")
    packets = {}
    for task, case in plan["cases"].items():
        checks = {}
        for fold, omitted in case["splits"].items():
            _, _, data = engine._input(task, omitted)
            decision, interpretation = _verify_fold(
                root / task / fold,
                completed["decisions"][f"{task}/{fold}"],
                plan["implementation"],
                data,
                omitted,
                guarded=guarded,
            )
            checks[fold] = {
                "decision": decision,
                "interpretation": interpretation,
                "omitted": omitted,
            }
        packets[task] = checks
    return completed["artifact_sha256"], packets


def _assess(directory: Path, entry: dict, rows: dict):
    omitted = entry["omitted"]
    if not omitted:
        return []
    if entry["decision"]["status"] == "selected":
        model = sealed_read(directory / "model.json")
        if entry["decision"]["model"] != model["artifact_sha256"]:
            raise ValueError("Forecast model changed")
        return joint_forecast_score.score_fold(model, [rows[k] for k in omitted])
    return [
        {"event": k, "status": "abstained", "reason": entry["decision"]["reason"]}
        for k in omitted
    ]


def conclude(events: list[str], rows: list[dict], full: dict) -> dict:
    """Missing predictions stay in the denominator. No provisional model is ranked."""
    if sorted(events) != sorted(r["event"] for r in rows):
        raise ValueError("Omitted events must cover the training set exactly once")
    cv = joint_forecast_score.summarize(rows)
    final = full["interpretation"]
    reasons = list(cv["reasons"])
    if final["forecast"] != "selected":
        reasons.append("no_all_training_export")
    return {
        "outcome": "abstain" if reasons else "conditional_forecast",
        "reasons": reasons,
        "forecast_review": cv,
        "minimum_complete_rms_allowance_sd": sqrt(cv["nmse"])
        if cv["forecasted"] == cv["expected"]
        else None,
        "recommended_model": None if reasons else final["hypothesis"]["model"],
        "all_training": final,
    }


def run(root: Path, tasks: tuple[str, ...] = run_joint_rehearsal.TASKS):
    """Keep training selections immutable. Pin each assessment to the decision."""
    source, packets = _verify(root, tasks)
    code = {
        p.name: content_hash(p.read_text())
        for p in (
            Path(__file__),
            Path(joint_forecast_score.__file__),
            Path(explain_integrated_decision.__file__),
            Path(audit_integrated_contrasts.__file__),
        )
    }
    pin = sealed_write(
        root / "evaluation" / "plan.json", {"completed": source, "code": code}
    )
    results = {}
    for task, decisions in packets.items():
        _, events, data = engine._input(task, [])
        ids = {r["trajectory_id"]: r for r in events}
        if data != sealed_read(root / task / "full" / "plan.json")["input"]:
            raise ValueError("Events changed during scoring")
        ledger, folds = [], {}
        for fold, item in decisions.items():
            decision = item["decision"]
            record = sealed_write(
                root / "evaluation" / task / f"{fold}.json",
                {
                    "upstream": pin["artifact_sha256"],
                    "decision": decision["artifact_sha256"],
                    "interpretation": item["interpretation"],
                    "predictions": _assess(root / task / fold, item, ids),
                },
            )
            ledger.extend(record["predictions"])
            folds[fold] = {
                "assessment": record["artifact_sha256"],
                "status": decision["status"],
                "model": decision.get("id"),
                "reason": decision.get("reason"),
                "training_nmse": decision.get("nmse"),
                "attempts": decision["fits"],
                "work": decision["work"],
                "omitted": item["omitted"],
                "required_effects": decision.get("required_effects", []),
                "open_inputs": item["interpretation"].get("unconfirmed_inputs", []),
            }
        results[task] = conclude(data["events"], ledger, decisions["full"]) | {
            "folds": folds
        }
    return sealed_write(
        root / "assessment.json",
        {"evaluation": pin["artifact_sha256"], "training_only": True, "cases": results},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run_joint_rehearsal.ROOT)
    args = cli.parse_args()
    with _lock(args.root):
        results = run(args.root)
    for task, r in results["cases"].items():
        cv = r["forecast_review"]
        print(
            task,
            r["outcome"],
            cv["forecasted"],
            cv["expected"],
            cv["nmse"],
            r["reasons"],
        )
    print(results["artifact_sha256"])
