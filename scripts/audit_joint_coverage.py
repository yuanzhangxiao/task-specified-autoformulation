"""Audit required input opportunities and forecast tolerances without refitting.

Only public training complements inform the schedule screen. Locked forecasts
are read separately for the final threshold review. Nothing is written back.
"""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.fitting_input_support import _coverage
from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.staged_topology import content_hash
from scripts import run_joint_rehearsal as study
from scripts import score_joint_rehearsal as score


def opportunities(contract: dict, rows: list[dict]) -> dict:
    """Apply only the necessary schedule conditions of fit_contrasts.assess."""
    train = _rows(rows, "train")
    required = set(contract.get("required_inputs", []))
    if not required <= train[0].inputs.keys():
        raise ValueError("Unknown required input")
    evidence, blockers = {}, {}
    for driver in sorted(required):
        info = _coverage({r.trajectory_id: r.inputs[driver] for r in train})
        status = info["status"]
        evidence[driver] = {"support": status, "rare_ids": info["rare_ids"]}
        if status in ("unexcited", "constant"):
            blockers[driver] = status
        elif status == "single_event":
            pairs = schedule_pairs(rows, driver)
            evidence[driver]["schedule_pairs"] = pairs
            if not pairs:
                blockers[driver] = "no_match"
    return {"inputs": evidence, "blockers": blockers}


def _screen(root: Path, task: str, entry: dict) -> dict:
    """Reproduce the public interpretation using only this fitting complement."""
    text, rows, identity = study.engine._input(task, entry["omitted"])
    decision = entry["decision"]
    if identity != sealed_read(root / "plan.json")["input"]:
        raise ValueError("Training complement changed")
    read = study.engine.prose_reader.incumbent(text, rows)
    if read is None and not decision.get("intake"):
        return {"inputs": None, "blockers": {}, "status": "uninterpreted"}
    intake = sealed_read(root / "intake.json")
    if (
        read is None
        or read != (intake["reader"], intake["contract"])
        or decision["intake"] != intake["artifact_sha256"]
    ):
        raise ValueError("Public interpretation changed")
    result = opportunities(read[1], rows)
    if result["blockers"] and decision["status"] == "selected":
        raise ValueError("Selected model violates required schedule conditions")
    return result | {"status": "blocked" if result["blockers"] else "open"}


def threshold_review(conclusion: dict) -> dict:
    """Vary only the final forecast limit. Every other gate stays fixed."""
    cv = conclusion["forecast_review"]
    fixed = [r for r in conclusion["reasons"] if r != "mean_nmse_above_limit"]
    complete = cv["expected"] == cv["forecasted"]
    return {
        "forecasted": cv["forecasted"],
        "expected": cv["expected"],
        "conditional_nmse": cv["nmse"],
        "fixed_blockers": fixed,
        "minimum_complete_rms_allowance_sd": sqrt(cv["nmse"]) if complete else None,
        "minimum_passing_nmse_limit": cv["nmse"] if complete and not fixed else None,
    }


def _case(root: Path, task: str, entries: dict, case: dict, pin: str) -> dict:
    """Count each blocked complement once, including all its parent and retry work."""
    if entries.keys() != case["folds"].keys():
        raise ValueError("Incomplete fold ledger")
    folds, forecasts, events = {}, [], []
    blocked_calls = blocked_events = total = 0
    for fold, entry in entries.items():
        omitted, decision = entry["omitted"], entry["decision"]
        screen = _screen(root / task / fold, task, entry)
        detail = case["folds"][fold]
        record = sealed_read(root / "evaluation" / task / f"{fold}.json")
        rows = record["predictions"]
        if (
            record["artifact_sha256"] != detail["assessment"]
            or record["upstream"] != pin
            or record["decision"] != decision["artifact_sha256"]
            or record["interpretation"] != entry["interpretation"]
            or detail["work"] != decision["work"]
            or detail["omitted"] != omitted
            or sorted(r["event"] for r in rows) != sorted(omitted)
            or any(
                (r["status"] == "abstained") != (decision["status"] == "abstained")
                for r in rows
            )
        ):
            raise ValueError("Forecast ledger differs from locked decision")
        calls = decision["work"]["search_calls"]
        total += calls
        if screen["blockers"]:
            blocked_events += len(omitted)
            blocked_calls += calls
        folds[fold] = screen | {"omitted": omitted, "search_calls": calls}
        events.extend(omitted)
        forecasts.extend(rows)
    conclusion = score.conclude(events, forecasts, entries["full"])
    if conclusion != {k: v for k, v in case.items() if k != "folds"}:
        raise ValueError("Assessment differs from locked forecasts")
    return {
        "folds": folds,
        "search_calls": total,
        "blocked_search_calls": blocked_calls,
        "forecast_count_upper_bound": len(events) - blocked_events,
        "forecast": threshold_review(conclusion),
    }


def audit(root: Path) -> dict:
    """Authenticate the registered study and assessment without rerunning any fit."""
    plan = sealed_read(root / "plan.json")
    source, packets = score._verify(root, tuple(plan["cases"]))
    pin = sealed_read(root / "evaluation" / "plan.json")
    report = sealed_read(root / "assessment.json")
    modules = (
        score,
        score.joint_forecast_score,
        score.explain_integrated_decision,
        score.audit_integrated_contrasts,
    )
    code = {
        p.name: content_hash(p.read_text()) for p in (Path(m.__file__) for m in modules)
    }
    if (
        pin["code"] != code
        or pin["completed"] != source
        or report["evaluation"] != pin["artifact_sha256"]
        or report["training_only"] is not True
        or report["cases"].keys() != packets.keys()
    ):
        raise ValueError("Wrong assessment for joint training study")
    cases = {
        task: _case(root, task, entries, report["cases"][task], report["evaluation"])
        for task, entries in packets.items()
    }
    return {
        "training_only": True,
        "assessment": report["artifact_sha256"],
        "scope": "Schedule evidence only. A match does not establish causality.",
        "registered_forecast_nmse_limit": plan["policy"]["forecast"][
            "mean_nmse_at_most"
        ],
        "search_calls": sum(c["search_calls"] for c in cases.values()),
        "blocked_search_calls": sum(c["blocked_search_calls"] for c in cases.values()),
        "cases": cases,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    print(json.dumps(audit(cli.parse_args().root), indent=2, allow_nan=False))
