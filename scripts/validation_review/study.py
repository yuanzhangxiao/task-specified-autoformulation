"""Read the registered results without changing the estimand or choosing a model."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from scripts.coupled_revision.audit import panel_id
from scripts.feature_revision import features
from scripts.formal_evaluation import freeze, issue, requests, score
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks.observed import joint_counts

PINS = {
    "audit",
    "method",
    "release",
    "intake",
    "request",
    "outcomes",
    "predictions",
    "summary",
    "training_summary",
}


def _scores(root: Path, method: dict, expected: str, split: str) -> tuple:
    """Read every referenced score and check both registered averages."""
    folder = root / "results"
    summary = ids.read(folder / "summary.json", expected)
    plan = ids.read(folder / "plan.json", summary["plan"])
    if (
        summary["split"] != split
        or plan["split"] != split
        or plan["method"] != method[ids.DIGEST]
        or summary["scores"].keys() != method["tasks"].keys()
    ):
        raise ValueError("Different split, method or registration")
    reports = {}
    for name, item in method["tasks"].items():
        tag = item["binding"]["public"]
        scored = ids.read(folder / tag / "scores.json", summary["scores"][name])
        value = scored["value"]
        if (
            scored["plan"] != summary["plan"]
            or value["panel"] != item["panel"]
            or value["scales"] != item["scales"]
            or value["diagnostics"] is None
        ):
            raise ValueError("Different plan, panel, scales or incomplete diagnostics")
        reports[name] = value
    if any(summary[k] != v for k, v in score.aggregate(reports).items()):
        raise ValueError("Different aggregate")
    return plan, summary, reports


def _comparison(sample: dict, train: list[dict]) -> dict:
    """Report overlap of full requests separately from external inputs alone."""
    row = sample["schedule"]
    return {
        "seen_schedule": any(row == ref["schedule"] for ref in train),
        "seen_inputs": any(
            all(row[k] == ref["schedule"][k] for k in ("time", "inputs"))
            for ref in train
        ),
    }


def _groups(diag: dict) -> dict:
    """Map every physical feature to its original checks and target label."""
    by_output = defaultdict(dict)
    for i, j, feature, missed in features._groups(diag):
        by_output[i, j][feature] = {
            "checks": list(features.KINDS[feature]),
            "missed": missed,
        }
    raw = {(q["row"], q["output"]): q["tests"] for q in diag["shapes"]}
    return {
        (i, diag["targets"][j]): {"groups": by_output[i, j], "checks": tests}
        for (i, j), tests in raw.items()
    }


def _case(
    info: dict, rows: list, result: dict, training: dict, schedules: list, prior: list
) -> dict:
    """Keep all supplied inputs separate from the post-issuance observations."""
    diag = result["diagnostics"]
    groups = _groups(diag)
    events = []
    for i, (row, forecast, sample) in enumerate(
        zip(rows, result["events"], schedules, strict=True)
    ):
        if forecast["event"] != row["trajectory_id"]:
            raise ValueError("Different event order")
        events.append(
            {
                **forecast,
                **_comparison(sample, prior),
                "schedule": sample["schedule"],
                "observed": row["targets"],
                "criteria": {y: groups[i, y] for y in diag["targets"]},
            }
        )
    return {
        "interface": info["interface"],
        "assumptions": info["assumptions"],
        "formal": info["binding"]["formal"],
        "panel": info["panel"],
        "validation_panel": panel_id(rows),
        "train": training["summary"]["mean"],
        "train_events": training["summary"]["events"],
        "val": result["summary"]["mean"],
        "targets": diag["targets"],
        "scales": result["scales"],
        "per_target": result["per_target"],
        "events": events,
        "counts": joint_counts([diag]),
        "contrasts": diag["contrasts"],
        "landmarks": diag["landmarks"],
        "paths": result["paths"],
        "conclusion": result["scientific_conclusion"],
    }


def describe(cases: dict) -> dict:
    """Quantify replication, coverage and timing without treating aliases as trials."""
    panels = defaultdict(set)
    sizes = {}
    for c in cases.values():
        panels[c["panel"]].add(c["validation_panel"])
        sizes[c["validation_panel"]] = len(c["events"])
    events = [e for c in cases.values() for e in c["events"]]
    curves = [y for e in events for y in e["observed"].values()]
    pairs = [p for c in cases.values() for p in c["contrasts"]["pairs"]]
    landmarks = [mark for c in cases.values() for mark in c["landmarks"]]
    return {
        "matching_partition": (
            len(panels) == len(sizes) and all(len(v) == 1 for v in panels.values())
        ),
        "validation_panels": len(sizes),
        "events_once_per_validation_panel": sum(sizes.values()),
        "histories": len(curves),
        "scored_samples": sum(len(y) - 1 for y in curves),
        "seen_schedule": sum(e["seen_schedule"] for e in events),
        "seen_inputs": sum(e["seen_inputs"] for e in events),
        "max_abs_start_error": max(
            abs(v) for e in events for v in e["start_error"].values()
        ),
        "no_auxiliary_change": [
            sum(p["adequate"] for p in pairs if not p["changed_auxiliaries"]),
            sum(not p["changed_auxiliaries"] for p in pairs),
        ],
        "peak_pair_found": [
            sum(bool(p["predicted_pair"]) for p in landmarks if p["observed_pair"]),
            sum(bool(p["observed_pair"]) for p in landmarks),
        ],
        "extra_peak_pair": [
            sum(bool(p["predicted_pair"]) for p in landmarks if not p["observed_pair"]),
            sum(not p["observed_pair"] for p in landmarks),
        ],
    }


def load(root: Path, train_root: Path, pins: dict) -> dict:
    """Build only a validation report with the registered training comparison."""
    ids.exact(pins, PINS)
    method = freeze.load(root / "method", pins["method"])
    custody = ids.read(root / "intake/commitments.json", pins["intake"])
    if custody["split"] != "val" or any(
        custody[k] != pins[k] for k in ("release", "method", "request", "outcomes")
    ):
        raise ValueError("Wrong validation release or commitments")
    public = ids.read(root / "intake/public/requests.json", pins["request"])
    issued = ids.read(root / "issued/predictions.json", pins["predictions"])
    if public["split"] != "val":
        raise ValueError("Only validation outcomes may be reviewed")
    issue.validate(method, public, issued)
    plan, summary, reports = _scores(root, method, pins["summary"], "val")
    if any(plan[k] != pins[k] for k in ("request", "outcomes", "predictions")) or (
        summary["variants"] != custody["variants"]
        or summary["event_summary"]["events"] != custody["events"]
    ):
        raise ValueError("Different validation batch or roster")
    prior, ref, training = _scores(
        train_root, method, pins["training_summary"], "train"
    )
    train = ids.read(train_root / "intake/public/requests.json", prior["request"])
    if train["split"] != "train":
        raise ValueError("Expected training requests")
    requests.schedules(method, train)
    outcomes = ids.read(root / "intake/private/outcomes.json", pins["outcomes"])
    rows = score._restore(method, public, outcomes)
    cases = {}
    for name, item in method["tasks"].items():
        tag = item["binding"]["public"]
        if score.task(item, rows[name], issued["predictions"][tag]) != reports[name]:
            raise ValueError("Different numerical or diagnostic record")
        cases[name] = _case(
            item,
            rows[name],
            reports[name],
            training[name],
            public["batch"][tag],
            train["batch"][tag],
        )
    return {
        "pins": pins,
        "summary": summary,
        "training": ref,
        "coverage": describe(cases),
        "cases": cases,
    }
