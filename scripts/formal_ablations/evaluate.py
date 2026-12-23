"""Rebind only a comparison's fitted models. Reuse the frozen issuer and scorer."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import freeze, issue, score
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import forecast
from scripts.protected_rehearsal import detached, predict

from . import archives, design

ROOT = design.OUTPUT / "evaluation"
ORIGIN = {
    "train": design.METHOD.parent,
    "val": Path("output/formal-validation-20261223"),
}
KEY = ids.DIGEST


def policies() -> tuple[str, ...]:
    cfg = design.controls()
    return (
        cfg["primary_comparator"],
        *cfg["replay"],
        *cfg["training_controls"],
        *cfg["source_controls"],
    )


def archive(arm: str) -> Path:
    if arm not in policies():
        raise ValueError("Unregistered comparison")
    if arm in design.controls()["training_controls"]:
        return design.ORION / arm
    return design.OUTPUT / "controls" / arm


def _replace(directory: Path, spec: dict, old: dict, task: dict, cost: dict) -> dict:
    """Assert all original fallbacks, labels and training scales survive."""
    bind = task["binding"]
    tag = bind["public"]
    if old | {"selection": spec["selection"]} != spec or tag != spec["public"]:
        raise ValueError("Comparison changed the original numerical portfolio")
    parsed = forecast.validate(bind, bind[KEY])
    saved, item, _, _ = predict.load(directory / tag, spec["selection"])
    routes = freeze._routes(saved, item)
    names = bind["names"]
    scales = task["scales"]
    if (
        item["public"] != tag
        or item["order"] != old["order"]
        or saved["base"] != old["original"]
        or saved["revision"] != cost["decision"]
        or saved["scales"] != {k: scales[v] for k, v in names.items() if v in scales}
        or [r for r in routes if r["method"]]
        != [r for r in task["routes"] if r["method"]]
        or len(routes) != len(task["routes"])
    ):
        raise ValueError(
            "Changed archive, input binding, coverage, scales or fallbacks"
        )
    graph = saved["graph"]
    return task | {
        "binding": forecast.binding(parsed, tag, spec["selection"]),
        "routes": routes,
        "paths": graph["paths"],
        "scientific_conclusion": graph["scientific_conclusion"],
    }


def register(arm: str, primary: dict) -> dict:
    """A control has a distinct identity, even for unchanged predictions."""
    source = archive(arm)
    manifest, ledger = archives.verify_account(source, arm)
    dest = ROOT / arm / "method"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "MODELS.zip"
    if not path.exists():
        copyfile(source / "MODELS.zip", path)
    if (
        ids.sha(path) != ledger["archive"]
        or manifest["tasks"].keys() != primary["tasks"].keys()
        or primary[KEY] != design.controls()["primary_method"]
    ):
        raise ValueError("Model archive or comparison roster changed")
    with TemporaryDirectory(dir=dest) as scratch:
        detached.unpack(path, Path(scratch), manifest)
        tasks = {
            name: _replace(
                Path(scratch),
                spec,
                primary["manifest"]["tasks"][name],
                primary["tasks"][name],
                ledger["tasks"][name],
            )
            for name, spec in manifest["tasks"].items()
        }
    metadata = {
        "baseline": primary[KEY],
        "condition": arm,
        "effort": ledger[KEY],
        "code": design.sources("archives", "evaluate"),
    }
    updated = {k: v for k, v in primary.items() if k != KEY} | {
        "models": ledger["archive"],
        "manifest": manifest,
        "tasks": tasks,
        "comparison": metadata,
    }
    method = ids.write(dest / "method.json", updated)
    return freeze.load(dest, method[KEY])


def original(split: str, kind: str) -> dict:
    paths = {
        "outcomes": "intake/private/outcomes.json",
        "request": "intake/public/requests.json",
        "predictions": "issued/predictions.json",
        "score": "results/summary.json",
    }
    return ids.read(ORIGIN[split] / paths[kind], design.controls()[split][kind])


def _schedules(primary_request: dict, method: str, split: str) -> dict:
    if (
        split not in ORIGIN
        or primary_request["split"] != split
        or primary_request["method"] != design.controls()["primary_method"]
    ):
        raise ValueError("Only registered schedules may be reused")
    return {"batch": primary_request["batch"], "method": method, "split": split}


def emit(arm: str, method_id: str, split: str, workers: int) -> dict:
    """Public-only issuance, with independently verifiable per-event resume."""
    request = original(split, "request")
    dest = ROOT / arm / split
    dest.mkdir(exist_ok=True, parents=True)
    batch = ids.write(dest / "requests.json", _schedules(request, method_id, split))
    issued = issue.issue(
        dest.parent / "method",
        method_id,
        dest / "requests.json",
        batch[KEY],
        dest / "issued",
        workers,
    )
    if arm == "frozen" and (
        issued["predictions"] != original(split, "predictions")["predictions"]
    ):
        raise ValueError("Primary replay differs from the archived forecasts")
    return {"method": method_id, "request": batch[KEY], "predictions": issued[KEY]}


def _check_loss(report: dict, expected: dict, labels: dict) -> None:
    rows = report["events"]
    if list(expected) != [r["event"] for r in rows]:
        raise ValueError("Unmatched fitting events")
    for event in rows:
        values = {labels[k]: v for k, v in expected[event["event"]].items()}
        observed = event.get("per_target", {})
        if (
            event["fallback"]
            or values.keys() != observed.keys()
            or any(
                not math.isclose(observed[k], v, rel_tol=1e-10, abs_tol=1e-12)
                for k, v in values.items()
            )
        ):
            raise ValueError("Detached forecast disagrees with the training fit")


def verify_training(arm: str, method: dict, result: dict, reports: dict) -> dict:
    """Compare to the training solver's own event losses or full detached records."""
    source = archive(arm)
    ledger = ids.read(source / "effort.json", method["comparison"]["effort"])
    if arm in design.controls()["training_controls"]:
        info = sealed_read(source / "verified.json")
        if (
            info["effort"] != ledger[KEY]
            or info["archive"] != method["models"]
            or info["tasks"].keys() != reports.keys()
            or not math.isclose(info["mean"], result["mean"], abs_tol=1e-12)
            or any(
                info["tasks"][k]["digest"] != v["prediction_receipts"]
                for k, v in reports.items()
            )
        ):
            raise ValueError("Orion's independent training receipts differ")
        return {"independent": info[KEY], "matched": len(reports)}
    checked = 0
    for name, task in method["tasks"].items():
        bind = task["binding"]
        own = ledger["tasks"][name]
        decision = ids.read(source / bind["public"] / "decision.json", own["decision"])
        if decision["expected_training"] is not None:
            _check_loss(reports[name], decision["expected_training"], bind["names"])
            checked += 1
        elif any(r["method"] is None for r in task["routes"]):
            raise ValueError("Missing the training forecast for a revised model")
    return {"matched": checked, "original_only": len(reports) - checked}


def read_scores(root: Path, method: dict, summary: dict) -> dict:
    if summary["scores"].keys() != method["tasks"].keys():
        raise ValueError("Incomplete score coverage")
    return {
        name: ids.read(
            root / "results" / task["binding"]["public"] / "scores.json",
            summary["scores"][name],
        )["value"]
        for name, task in method["tasks"].items()
    }


def measure(arm: str, split: str, receipt: dict) -> dict:
    """Score an already sealed batch without applying a second selection rule."""
    dest = ROOT / arm / split
    directory = dest.parent / "method"
    method = freeze.load(directory, receipt["method"])
    if method["comparison"]["condition"] != arm:
        raise ValueError("Wrong comparison")
    original_key = original(split, "outcomes")
    if original_key["request"] != design.controls()[split]["request"]:
        raise ValueError("Changed answer key")
    key = ids.write(
        dest / "outcomes.json",
        {"request": receipt["request"], "answers": original_key["answers"]},
    )
    result = score.evaluate(
        directory,
        receipt["method"],
        dest / "requests.json",
        receipt["request"],
        dest / "issued/predictions.json",
        receipt["predictions"],
        dest / "outcomes.json",
        key[KEY],
        dest / "results",
    )
    reports = read_scores(dest, method, result)
    if arm == "frozen":
        initial = original(split, "score")
        if reports != read_scores(ORIGIN[split], method, initial):
            raise ValueError("Primary scores differ from the frozen values")
    audit = verify_training(arm, method, result, reports) if split == "train" else {}
    return ids.write(
        dest / "complete.json",
        {
            **receipt,
            "outcomes": key[KEY],
            "score": result[KEY],
            "mean": result["mean"],
            "training_check": audit,
            "reports": content_hash(reports),
            "split": split,
            "arm": arm,
        },
    )


def train(arms: list[str], workers: int) -> None:
    primary = design.method()
    for arm in arms:
        method = register(arm, primary)
        print(arm, "bound", method[KEY], flush=True)
        committed = emit(arm, method[KEY], "train", workers)
        record = measure(arm, "train", committed)
        print(arm, record["mean"], record["training_check"], record[KEY], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", choices=policies(), nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    options = parser.parse_args()
    train(options.arms, options.workers)
