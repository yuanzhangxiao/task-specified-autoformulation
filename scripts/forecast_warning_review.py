"""Describe the locked forecast and feature tradeoff using supplied input ranges."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import forecast_parent_sensitivity as sensitivity
from scripts import score_forecast_acceptance as score


def outside(training: list[dict], schedules: dict) -> list[dict]:
    """Use the extrema of external input schedules. No response is needed."""
    findings = []
    for k, v in sorted(schedules.items()):
        lo = min(min(r["inputs"][k]) for r in training)
        hi = max(max(r["inputs"][k]) for r in training)
        if min(v) < lo or max(v) > hi:
            findings.append(
                {"driver": k, "fit": [lo, hi], "schedule": [min(v), max(v)]}
            )
    return findings


def collect(source: Path, task: str, results: dict) -> list[dict]:
    """Annotate the original four-fold predictions without changing a decision."""
    rows = []
    for fold, entry in results["folds"].items():
        packet = sealed_read(source / "diagnostics" / task / f"{fold}.json")
        if packet["artifact_sha256"] != entry["artifact"]:
            raise ValueError("Changed diagnostic")
        for e in packet["rows"]:
            rows.append(e | {"fold": fold, "route": entry["route"]})
    return rows


def group(rows: list[dict], observations: list[dict]) -> dict:
    """Separate forecast coverage, losses and excursion misses by observed range."""
    ids = {r["trajectory_id"]: r for r in observations}
    if sorted(r["event"] for r in rows) != sorted(ids):
        raise ValueError("Expected one row per event")
    ledger = []
    for row in rows:
        event = row["event"]
        train = [ids[r["event"]] for r in rows if r["fold"] != row["fold"]]
        risk = outside(train, ids[event]["inputs"])
        ledger.append(row | {"outside": risk})
    predicted = [r for r in ledger if r["status"] == "forecast"]
    return {
        "outside": score.risk([r for r in predicted if r["outside"]]),
        "inside": score.risk([r for r in predicted if not r["outside"]]),
        "range_flags": {r["event"]: r["outside"] for r in ledger},
    }


def single(root: Path) -> dict:
    """Evaluate a separate parent-only sensitivity study after all models are sealed."""
    plan, lock, records = sensitivity.choices(root)
    task = plan["task"]
    _, observations, _ = sensitivity.engine._input(task, [])
    by_id = {r["trajectory_id"]: r for r in observations}
    rows = []
    for event, choice in records.items():
        if choice["model"] is None:
            row = {"event": event, "status": "abstained"}
        else:
            train = [r for k, r in by_id.items() if k != event]
            model = choice["model"]
            packet = sensitivity.engine.intake.public.PUBLIC / plan["data"]["release"]
            audit = score.independent.audit(
                packet, model["contract"], model["spec"], model["fit"], train
            )
            sample = by_id[event]
            (raw,) = score.scoring.score_fold(model, [sample])
            row = score.diagnostics(raw, sample, choice) | {
                "mechanisms": audit["status"]
            }
        rows.append(row | {"route": choice["route"], "fold": event})
    issued = [r for r in rows if r["status"] == "forecast"]
    return {
        "choices": lock["artifact_sha256"],
        "task": task,
        "original": sum(r["route"] == "original" for r in issued),
        "cv": score.scoring.summarize(rows),
        "risk": score.risk(issued),
        "range": group(rows, observations),
        "rows": rows,
    }


def run(root: Path, parent_study: Path, source: Path = score.study.ROOT) -> dict:
    """Post-hoc stratification. Input range has no veto power."""
    assessment = sealed_read(root / "summary.json")
    plan = sealed_read(root / "plan.json")
    if plan["original"] != sealed_read(source / "completed.json")["artifact_sha256"]:
        raise ValueError("Changed rehearsal")
    ranges = {}
    for task, outcome in assessment["cases"].items():
        _, observations, identity = sensitivity.engine._input(task, [])
        if identity != sealed_read(source / task / "full" / "plan.json")["input"]:
            raise ValueError("Changed training data")
        ranges[task] = group(collect(root, task, outcome), observations)
    return sealed_write(
        root / "sensitivity.json",
        {
            "source": assessment["artifact_sha256"],
            "ranges": ranges,
            "implementation": content_hash(Path(__file__).read_text()),
            "single": single(parent_study),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=score.experiment.ROOT)
    cli.add_argument("--parents", type=Path)
    cli.add_argument("--source", type=Path, default=score.study.ROOT)
    args = cli.parse_args()
    with _lock(args.root):
        result = run(args.root, args.parents or args.root / "single", args.source)
    k = result["single"]["task"]
    print(k, result["ranges"][k]["inside"], result["ranges"][k]["outside"])
    print(result["single"]["original"], result["single"]["risk"])
    print(result["artifact_sha256"])
