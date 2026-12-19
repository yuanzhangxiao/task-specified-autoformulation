"""One locked prediction submission to an external, training-only challenge."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write

from . import locks, release


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _packet(directory: Path, name: str, entry: dict) -> Path:
    if not name.isidentifier():
        raise ValueError("Invalid packet name")
    folder = directory / "public" / name
    if (
        digest(folder / "proposer_prompt.txt") != entry["prompt_sha256"]
        or digest(folder / "train.json") != entry["train_sha256"]
    ):
        raise ValueError("Modified public challenge")
    return folder


def train(root: Path, directory: Path, expected: str) -> dict:
    """Complete the whole roster without even opening the input schedules."""
    path = directory / "protocol.json"
    protocol = release.read_json(path)
    if (
        digest(path) != expected
        or protocol.get("status") != "training_only"
        or not protocol.get("cases")
    ):
        raise ValueError("Require registered protocol, training data and digest")
    code = {"release": release.implementation(), "boundary": locks.revision("blind")}
    pin = locks.pin(root, {"protocol_sha256": expected, "hypothesis": 0}, code)
    decisions = {}
    for name, item in sorted(protocol["cases"].items()):
        packet = _packet(directory, name, item)
        chosen = release.fit_packet(root / name, packet)
        decisions[name] = {
            "export": chosen["artifact_sha256"],
            "public_ids": [r["trajectory_id"] for r in release.packet(packet)[1]],
            "route": chosen["route"],
            "reason": chosen["reason"],
        }
        print(name, chosen["engine"], chosen["route"], flush=True)
    if code != {
        "release": release.implementation(),
        "boundary": locks.revision("blind"),
    }:
        raise ValueError("Implementation changed")
    return sealed_write(
        root / "locked.json",
        {"plan": pin, "decisions": decisions, "protocol_sha256": expected},
    )


def issue(root: Path, directory: Path) -> dict:
    """Issue the primary hypothesis on every event. Record every failure."""
    decision = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    protocol = directory / "protocol.json"
    if (
        decision["plan"] != plan["artifact_sha256"]
        or decision["protocol_sha256"] != digest(protocol)
        or plan["config"] != {"protocol_sha256": digest(protocol), "hypothesis": 0}
        or plan["code"]
        != {"release": release.implementation(), "boundary": locks.revision("blind")}
    ):
        raise ValueError("Changed blind protocol")
    registry = release.read_json(protocol)
    if set(decision["decisions"]) != set(registry["cases"]):
        raise ValueError("Partial lock")
    outputs = {}
    records = {}
    for name, item in sorted(registry["cases"].items()):
        choice = decision["decisions"][name]
        _packet(directory, name, item)
        path = directory / "prediction" / name / "inputs.json"
        if path.is_symlink() or digest(path) != item["prediction_sha256"]:
            raise ValueError("Unexpected prediction inputs")
        export = sealed_read(root / name / "export.json")
        if export["artifact_sha256"] != choice["export"]:
            raise ValueError("Mismatched decision receipt")
        cases = release.read_json(path)
        if set(cases) != {"name", "rows"} or cases["name"] != "predict":
            raise ValueError("Expected prediction inputs")
        responses = {}
        statuses = {}
        for event in cases["rows"]:
            key = event.pop("trajectory_id")
            if (
                set(event) != {"inputs", "initial", "time", "auxiliaries", "covariates"}
                or key in responses
                or key in choice["public_ids"]
            ):
                raise ValueError("Unexpected event columns or event overlap")
            responses[key] = None
            statuses[key] = "abstained"
            if export["route"] != "abstain":
                try:
                    (responses[key],) = release.predict(export, [event])
                    statuses[key] = "forecast"
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    statuses[key] = "failed: " + str(exc)
        outputs[name] = responses
        records[name] = statuses
    result = root / "predictions.json"
    if result.exists():
        if release.read_json(result) != outputs:
            raise ValueError("Predictions changed")
    else:
        atomic_json(result, outputs)
    return sealed_write(
        root / "receipt.json",
        {
            "lock": decision["artifact_sha256"],
            "sha256": digest(result),
            "statuses": records,
        },
    )


def run(root: Path, directory: Path, expected: str) -> dict:
    with _lock(root):
        train(root, directory, expected)
        return issue(root, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(run(args.root, args.challenge, args.sha256)["sha256"])
