"""Assess one public training packet without an experiment archive or prior grades."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.independent_verifier import training

from . import engine


def implementation() -> dict[str, str]:
    """Fingerprint the public evaluator and dependencies, independently of data."""
    root = Path(__file__).resolve().parents[1]
    dependencies = (
        "controlled_recovery",
        "effect_verifier",
        "feedback_paths",
        "flow_verifier",
        "formal_evaluation",
        "graph_release",
        "hypothesis_selection",
        "independent_verifier",
        "joint_construction",
        "mechanism_effects",
        "mechanism_scope",
        "process_evidence",
    )
    return {
        str(p.relative_to(root)): ids.sha(p)
        for d in dependencies
        for p in sorted((root / d).glob("*.py"))
    }


def fitted(item: dict) -> dict:
    """Project a fitted object to just the mathematical model and numerical receipts."""
    option, result = item["option"], item["result"]
    if not isinstance(option, dict) or not isinstance(result, dict):
        raise ValueError("Expected a typed fitted record")
    types = option.keys() & {"model", "readout"}
    if len(types) != 1:
        raise ValueError("Expected one mathematical realization")
    kind = next(iter(types))
    return {
        "option": {kind: option[kind]},
        "result": {k: result[k] for k in ("edges", "issues", "theta", "loss")},
    }


def check(obj: dict, key: str) -> None:
    """Allow no extra envelope fields, grades, code, or other data splits."""
    ids.exact(obj, {"version", "packet", "reading", "limits", "trials"})
    trials = obj["trials"]
    if (
        type(obj["version"]) is not int
        or obj["version"] != 1
        or obj["packet"] != key
        or not isinstance(obj["limits"], list)
        or not isinstance(obj["reading"], dict)
        or not isinstance(trials, dict)
        or not trials
    ):
        raise ValueError("Expected a task-matched verification request")
    for name, item in trials.items():
        ids.exact(item, {"option", "result"})
        ids.exact(item["result"], {"edges", "issues", "theta", "loss"})
        if fitted(item) != item or not name.strip():
            raise ValueError("Unknown trial field or empty identifier")
        result = item["result"]
        if (
            result["issues"] != []
            or not isinstance(result["edges"], list)
            or not isinstance(result["theta"], list)
            or not all(
                type(v) in (float, int) and math.isfinite(v)
                for v in [result["loss"], *result["theta"]]
            )
            or result["loss"] < 0
        ):
            raise ValueError("Expected an eligible fitted vector")


def assess(packet: Path, request: Path, dest: Path, *, verify=False) -> dict:
    """One immutable pool per output directory. Recompute its evidence on demand."""
    if request.is_symlink() or not request.is_file() or dest.is_symlink():
        raise ValueError("Need a regular request and local destination")
    if dest.resolve().is_relative_to(packet.resolve()):
        raise ValueError("Keep outputs outside the public packet")
    if (
        packet.is_symlink()
        or not packet.is_dir()
        or {p.name for p in packet.iterdir()} != training.FILES
    ):
        raise ValueError("Expected a public packet")
    files = {p.name: ids.sha(p) for p in packet.iterdir()}
    task = training.receive(packet)
    law = read_seal(packet / "observation.json")
    if files != {p.name: ids.sha(p) for p in packet.iterdir()}:
        raise ValueError("Training packet changed during loading")
    obj = read_json(request)
    check(obj, packet.name)
    items = obj["trials"]
    config = {
        "version": obj["version"],
        "request": ids.content_hash(obj),
        "files": files,
    }

    def score():
        return locks.plain(
            engine.assess(task, items, obj["reading"], law, limits=obj["limits"])
        )

    with _lock(dest):
        path = dest / "assessment.json"
        if path.is_symlink() or (dest / "plan.json").is_symlink():
            raise ValueError("Invalid output")
        if verify and not (path.is_file() and (dest / "plan.json").is_file()):
            raise ValueError("No existing assessment")
        pin = locks.pin(dest, config, implementation())
        if verify:
            return ids.read(path, ids.content_hash({"plan": pin, "value": score()}))[
                "value"
            ]
        return locks.stage(dest, "assessment", pin, score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify", action="store_true")
    parsed = parser.parse_args()
    decision = assess(**vars(parsed))["selection"]
    print(
        json.dumps(
            {
                k: decision[k]
                for k in ("decision", "primary", "scientific", "scientific_first")
            },
            sort_keys=True,
        )
    )
