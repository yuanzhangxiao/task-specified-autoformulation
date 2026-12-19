"""Rehearse the second release without access to an evaluator's hidden outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write

from . import blind, locks, pipeline, release


def protocol(path: Path, digest: str):
    p = path / "protocol.json"
    result = release.read_json(p)
    if (
        blind.digest(p) != digest
        or result.get("status") != "training_only"
        or not result.get("cases")
    ):
        raise ValueError("Unregistered challenge")
    return result["cases"]


def _code():
    return {
        "entry": locks.revision("blind", "challenge"),
        "pipeline": pipeline.implementation(),
    }


def freeze(root: Path, path: Path, digest: str) -> dict:
    """The evaluation design is unavailable to this step."""
    cases = protocol(path, digest)
    initial = _code()
    parent = locks.pin(root, {"protocol": digest, "alternative": 0}, initial)
    items = {}
    for case, info in sorted(cases.items()):
        folder = blind._packet(path, case, info)
        prompt, train = release.packet(folder)
        model = pipeline.fit(root / case, prompt, train)
        items[case] = {
            "training_ids": [r["trajectory_id"] for r in train],
            "decision": model["artifact_sha256"],
            "engine": model["engine"],
            "route": model["route"],
            "reason": model["reason"],
        }
        print(case, model["engine"], model["route"], flush=True)
    if initial != _code() or cases != protocol(path, digest):
        raise ValueError("Changed implementation or registry")
    return sealed_write(root / "locked.json", {"plan": parent, "decisions": items})


def _inputs(path, case, info, decision):
    p = path / "prediction" / case / "inputs.json"
    if (
        not case.isidentifier()
        or p.is_symlink()
        or blind.digest(p) != info["prediction_sha256"]
    ):
        raise ValueError("Changed prediction inputs")
    layout = release.read_json(p)
    if layout.keys() != {"name", "rows"} or layout["name"] != "predict":
        raise ValueError("Expected prediction inputs")
    events = {}
    for e in layout["rows"]:
        event_id = e.pop("trajectory_id")
        if (
            event_id in events
            or event_id in decision["training_ids"]
            or e.keys() != {"time", "initial", "inputs", "auxiliaries", "covariates"}
        ):
            raise ValueError("Overlap or unexpected measurements at prediction")
        events[event_id] = e
    return events


def predict(root: Path, path: Path) -> dict:
    frozen = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    cases = protocol(path, plan["config"]["protocol"])
    if (
        frozen["plan"] != plan["artifact_sha256"]
        or plan["code"] != _code()
        or frozen["decisions"].keys() != cases.keys()
        or plan["config"]["alternative"] != 0
    ):
        raise ValueError("Incomplete or changed lock")
    output, issued = {}, {}
    for case, info in sorted(cases.items()):
        record = frozen["decisions"][case]
        blind._packet(path, case, info)
        export = sealed_read(root / case / "export.json")
        if record["decision"] != export["artifact_sha256"]:
            raise ValueError("Invalid forecast decision")
        events = _inputs(path, case, info, record)
        values = dict.fromkeys(events)
        statuses = dict.fromkeys(events, "abstained")
        if record["route"] != "abstain":
            for key, event in events.items():
                try:
                    (values[key],) = pipeline.predict(export, [event])
                    statuses[key] = "forecast"
                except (ArithmeticError, ValueError, RuntimeError) as exc:
                    statuses[key] = "failed: " + str(exc)
        output[case] = values
        issued[case] = statuses
    p = root / "predictions.json"
    if p.exists():
        if release.read_json(p) != output:
            raise ValueError("Different forecasts on replay")
    else:
        atomic_json(p, output)
    return sealed_write(
        root / "receipt.json",
        {
            "lock": frozen["artifact_sha256"],
            "sha256": blind.digest(p),
            "statuses": issued,
        },
    )


def run(root: Path, path: Path, digest: str) -> dict:
    with _lock(root):
        freeze(root, path, digest)
        return predict(root, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(run(args.root, args.challenge, args.sha256)["sha256"])
