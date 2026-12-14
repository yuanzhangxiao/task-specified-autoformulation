"""Stage public clause extraction and one follow-up per identified mechanism."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import clause_reader as reader
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts import run_prose_reader as cohort
from scripts import run_sequence_aces as controller

ROOT = Path("output/clause-reader-20261214")


def _stage(
    root: Path, stage: str, cases: dict, requests: dict, context: str | None
) -> dict:
    tasks, calls = {}, {}
    for key, (release, text, rows) in cases.items():
        labels = {}
        for role, packet in requests[key].items():
            label = f"p{len(calls):02}"
            labels[role] = label
            calls[label] = packet
        tasks[key] = {
            "release": release,
            "prompt": content_hash(text),
            "training": content_hash(rows),
            "calls": labels,
        }
    path = root / stage
    plan = transport.prepare(path, calls) if calls else {}
    return sealed_write(
        path / "index.json",
        {
            "protocol": "public-clause-reader-v1",
            "tasks": tasks,
            "context": context,
            "requests": plan.get("sha256"),
        },
    )


def extract(root: Path, cases: dict) -> dict:
    """Build the first batch without any prior interpretations."""
    requests = {k: reader.extract(t, rows) for k, (_, t, rows) in cases.items()}
    return _stage(root, "extract", cases, requests, None)


def receipts(root: Path, index: dict) -> dict:
    """Return one answer per requested field, preserving failed calls as null."""
    replies = cohort.complete(root) if index["requests"] else {}
    return {
        k: {label: replies.get(pid) for label, pid in item["calls"].items()}
        for k, item in index["tasks"].items()
    }


def resolve(root: Path, cases: dict, index: dict, answers: dict) -> dict:
    """Tie each role question to a specific text and earlier extraction."""
    requests = {
        k: reader.resolve(t, rows, answers[k]["mechanisms"])
        for k, (_, t, rows) in cases.items()
    }
    return _stage(root, "resolve", cases, requests, content_hash([index, answers]))


def prepare(root: Path, cases: dict, stage: str) -> dict:
    """Rebuild and verify the upstream plan before preparing a requested stage."""
    first = extract(root, cases)
    if stage == "extract":
        return first
    if stage != "resolve":
        raise ValueError("Unknown stage")
    return resolve(root, cases, first, receipts(root / "extract", first))


def kind_first(root: Path, index: dict) -> dict:
    """Repeat only role assignment, changing just the position of the kind key."""
    parent = transport.worker.load_manifest(root / "resolve")
    if parent["sha256"] != index["requests"]:
        raise ValueError("Different original role requests")
    tasks = copy.deepcopy(index["tasks"])
    packets = {}
    for task in tasks.values():
        for slot, label in task["calls"].items():
            body = parent["requests"][label]
            schema = copy.deepcopy(body["response_format"]["json_schema"]["schema"])
            for variant in schema["properties"]["relation"]["anyOf"]:
                fields = variant["properties"]
                variant["properties"] = {"kind": fields["kind"], **fields}
            # The worker uses content hashes that ignore dict order. Separate
            # request labels keep the two sets of receipts noninterchangeable.
            key = "e" + label[1:]
            packets[key] = {"messages": body["messages"], "schema": schema}
            task["calls"][slot] = key
    path = root / "kind-first" / "resolve"
    plan = transport.prepare(path, packets, keep_order=True)
    for key, body in plan["requests"].items():
        before = parent["requests"]["p" + key[1:]]
        original = copy.deepcopy(body)
        variants = original["response_format"]["json_schema"]["schema"]["properties"][
            "relation"
        ]["anyOf"]
        for variant in variants:
            fields = variant["properties"]
            if next(iter(fields)) != "kind":
                raise ValueError("Expected kind before channel roles")
            variant["properties"] = dict(sorted(fields.items()))
        if json.dumps(original) != json.dumps(before):
            raise ValueError("A request changed beyond the property order")
    return sealed_write(
        path / "index.json",
        {
            "protocol": "clause-kind-first-v1",
            "tasks": tasks,
            "context": index["artifact_sha256"],
            "requests": plan["sha256"],
            "ordered_sha256": plan["ordered_sha256"],
        },
    )


def follow(root: Path, cases: dict, deadline: float) -> None:
    """Resume the submitted extraction and submit the immutable follow-up once."""
    if not (root / "extract/index.json").is_file():
        raise ValueError("Submit the extraction first")
    with _lock(root):
        for stage in ("extract", "resolve"):
            index = prepare(root, cases, stage)
            if not index["requests"]:
                continue
            path = root / stage
            status = transport.audit(path)
            if any(s["status"] in {"pending", "reserved"} for s in status.values()):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Resume using the original directory")
                if stage == "resolve":
                    # The remote transport creates a unique submission directory
                    # atomically. Reusing it reconciles even a lost scheduler reply.
                    sealed_write(
                        path / "follow.json", {"index": index["artifact_sha256"]}
                    )
                    try:
                        transport.remote(path, "submit")
                    except subprocess.CalledProcessError as exc:
                        if exc.returncode != 75:
                            raise
                controller.wait_until_complete(path, deadline)
                transport.remote(path, "fetch")
            print(stage, len(cohort.complete(path)), "valid", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["extract", "resolve", "kind-first", "follow"])
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--folder", type=Path, default=cohort.REWRITES)
    args = cli.parse_args()
    cases = cohort.pairs(args.folder)
    if args.step == "follow":
        follow(args.root, cases, time.monotonic() + 12 * 3600)
    else:
        if args.step == "kind-first":
            index = kind_first(args.root, prepare(args.root, cases, "resolve"))
        else:
            index = prepare(args.root, cases, args.step)
        print(
            index["artifact_sha256"],
            sum(len(t["calls"]) for t in index["tasks"].values()),
        )
