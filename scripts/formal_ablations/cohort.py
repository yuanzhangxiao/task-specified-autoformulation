"""Commit every training model, then every validation forecast, before scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import freeze, issue, score
from scripts.formal_evaluation import identity as ids

from . import archives, design, evaluate

DEST = design.OUTPUT / "cohort"
KEY = ids.DIGEST


def _checked(name: str, obj: dict) -> None:
    if obj.keys() != set(evaluate.policies()):
        raise ValueError("Missing or additional comparison in " + name)


def _identity() -> dict:
    return design.sources(
        "archives",
        "stops",
        "prefit",
        "competition",
        "sites",
        "swap",
        "source",
        "bank_audit",
        "evaluate",
        "cohort",
    )


def _train_row(arm: str, roster: dict, baseline: dict, original: dict) -> dict:
    dest = evaluate.ROOT / arm
    folder = dest / "train"
    source = evaluate.archive(arm)
    manifest, effort = archives.verify_account(source, arm)
    receipt = sealed_read(folder / "complete.json")
    method = freeze.load(dest / "method", receipt["method"])
    if (
        method["comparison"]
        != {
            "condition": arm,
            "baseline": design.controls()["primary_method"],
            "code": design.sources("archives", "evaluate"),
            "effort": effort[KEY],
        }
        or method["manifest"] != manifest
        or method["models"] != effort["archive"]
        or method["tasks"].keys() != roster.keys()
        or receipt["arm"] != arm
        or receipt["split"] != "train"
        or manifest["tasks"].keys() != roster.keys()
    ):
        raise ValueError("Changed trained recommendation, implementation or roster")
    for name, entry in method["tasks"].items():
        spec = manifest["tasks"][name]
        previous = roster[name]
        allowed = {"binding", "routes", "scientific_conclusion", "paths"}
        if (
            {k: v for k, v in entry.items() if k not in allowed}
            != {k: v for k, v in previous.items() if k not in allowed}
            or (
                previous["binding"]
                | {"selection": spec["selection"], KEY: entry["binding"][KEY]}
            )
            != entry["binding"]
            or entry["routes"][1:] != previous["routes"][1:]
            or baseline[name]["primary_decision"]
            != effort["tasks"][name]["primary_decision"]
        ):
            raise ValueError(
                "Changed construction input or independent comparison base"
            )
    request = ids.read(folder / "requests.json", receipt["request"])
    predictions = ids.read(folder / "issued/predictions.json", receipt["predictions"])
    issue.validate(method, request, predictions)
    key = ids.read(folder / "outcomes.json", receipt["outcomes"])
    report = ids.read(folder / "results/summary.json", receipt["score"])
    rows = evaluate.read_scores(folder, method, report)
    plan = ids.read(folder / "results/plan.json", report["plan"])
    if (
        request["batch"] != original["request"]["batch"]
        or key["answers"] != original["outcomes"]["answers"]
        or key["request"] != request[KEY]
        or any(
            plan[k] != receipt[k]
            for k in ("request", "method", "outcomes", "predictions", "split")
        )
        or content_hash(rows) != receipt["reports"]
        or receipt["mean"] != report["mean"]
        or any(report[k] != v for k, v in score.aggregate(rows).items())
        or any(
            v["prediction_receipts"]
            != content_hash(predictions["predictions"][roster[k]["binding"]["public"]])
            for k, v in rows.items()
        )
        or receipt["training_check"]
        != evaluate.verify_training(arm, method, report, rows)
    ):
        raise ValueError("Invalid training evidence at cohort lock")
    return {"method": method[KEY], "effort": effort[KEY], "train": receipt[KEY]}


def _auxiliary(primary: dict, arms: dict) -> dict:
    evidence = {}
    for loc, label in (
        ("prefit", "prefit"),
        ("bank-audit", "bank_audit"),
        ("controls/menus", "operation_sources"),
    ):
        path = design.OUTPUT / loc
        result = sealed_read(path / "verified.json")
        plan = ids.read(path / "plan.json", result["plan"])
        if plan["config"]["primary"] != primary[KEY] or any(
            _identity().get(k) != v for k, v in plan["code"].items()
        ):
            raise ValueError("Different comparison design")
        if label == "operation_sources":
            expected = {
                k: arms[k]["effort"] for k in design.controls()["source_controls"]
            }
            if result["arms"] != expected:
                raise ValueError("Response set not bound to training")
        else:
            if result["tasks"].keys() != primary["tasks"].keys():
                raise ValueError("Partial control")
            for name, row in result["tasks"].items():
                if "reason" in row:
                    continue
                if label == "prefit":
                    if row["early"]["accepted"] != row["late"]["accepted"]:
                        raise ValueError("Missed solution")
                else:
                    if len(row["verified"]) != 2:
                        raise ValueError("Incomplete bank control")
                    tag = primary["tasks"][name]["binding"]["public"]
                    for step, digest in enumerate(row["verified"]):
                        case = ids.read(
                            path / f"round{step}" / "runs" / tag / "decision.json",
                            digest,
                        )
                        if case["step"] != step:
                            raise ValueError("Unmatched bank step")
        evidence[label] = result[KEY]
    return evidence


def seal() -> dict:
    """Check archives, training predictions, original schedules and variant counts."""
    primary = design.method()
    original = {k: evaluate.original("train", k) for k in ("request", "outcomes")}
    baseline = archives.verify_account(evaluate.archive("frozen"), "frozen")[1]["tasks"]
    arms = {}
    with _lock(DEST):
        for arm in evaluate.policies():
            arms[arm] = _train_row(arm, primary["tasks"], baseline, original)
            print("verified", arm, arms[arm]["train"], flush=True)
        return ids.write(
            DEST / "training.json",
            {
                "source": primary[KEY],
                "arms": arms,
                "controls": _auxiliary(primary, arms),
                "code": _identity(),
            },
        )


def _read_cohort(directory: Path, expected: str) -> dict:
    cohort = ids.read(directory / "training.json", expected)
    _checked("training", cohort["arms"])
    if (
        cohort["code"] != _identity()
        or cohort["source"] != design.controls()["primary_method"]
        or len({v["method"] for v in cohort["arms"].values()}) != len(cohort["arms"])
    ):
        raise ValueError("Duplicated arm or changed validation cohort")
    return cohort


def issue_all(training: str, workers: int) -> dict:
    """A forecast-only pass. No outcome key, scoring, fitting or reranking."""
    cohort = _read_cohort(DEST, training)
    with _lock(DEST):
        receipts = {}
        for arm in evaluate.policies():
            method = cohort["arms"][arm]["method"]
            receipts[arm] = evaluate.emit(arm, method, "val", workers)
            print("issued", arm, receipts[arm]["predictions"], flush=True)
        return ids.write(DEST / "issued.json", {"training": training, "arms": receipts})


def check_issued(training: str, issued: str) -> dict:
    """Validate every request and issued trajectory before opening any control key."""
    cohort = _read_cohort(DEST, training)
    public = ids.read(DEST / "issued.json", issued)
    _checked("issuance", public["arms"])
    if public["training"] != training:
        raise ValueError("Unmatched forecast cohort")
    raw = evaluate.original("val", "request")
    for arm, receipt in public["arms"].items():
        entry = cohort["arms"][arm]
        directory = evaluate.ROOT / arm
        if receipt["method"] != entry["method"]:
            raise ValueError("A model changed after the training lock")
        method = freeze.load(directory / "method", entry["method"])
        if method["comparison"]["condition"] != arm:
            raise ValueError("Control name mismatch")
        batch = ids.read(directory / "val/requests.json", receipt["request"])
        forecasts = ids.read(
            directory / "val/issued/predictions.json", receipt["predictions"]
        )
        if batch["batch"] != raw["batch"] or batch["split"] != "val":
            raise ValueError("Public requests have changed")
        issue.validate(method, batch, forecasts)
    return public


def score_all(training: str, issued: str) -> dict:
    public = check_issued(training, issued)
    with _lock(DEST):
        completed = {}
        for arm in evaluate.policies():
            doc = evaluate.measure(arm, "val", public["arms"][arm])
            completed[arm] = doc[KEY]
            print("scored", arm, doc["mean"], doc[KEY], flush=True)
        return ids.write(
            DEST / "scored.json",
            {"training": training, "issued": issued, "arms": completed},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("seal")
    issue_cli = sub.add_parser("issue")
    issue_cli.add_argument("--training", required=True)
    issue_cli.add_argument("--workers", type=int, default=1)
    score_cli = sub.add_parser("score")
    score_cli.add_argument("--training", required=True)
    score_cli.add_argument("--issued", required=True)
    args = parser.parse_args()
    if args.action == "seal":
        doc = seal()
    elif args.action == "issue":
        doc = issue_all(args.training, args.workers)
    else:
        doc = score_all(args.training, args.issued)
    print(args.action, doc[KEY], flush=True)


if __name__ == "__main__":
    main()
