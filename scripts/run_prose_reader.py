"""Run paired, sequential GPT-OSS readings of independently reworded tasks."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import time
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import prose_reader as reader
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts import run_sequence_aces as controller
from scripts import staged_interpretation_20b as previous

ROOT = Path("output/hybrid-public-reading-20261213")
REWRITES = Path("output/independent-prose-20261213")


def pairs(folder: Path) -> dict:
    """Use only the earlier public cohort manifest, training split and new texts."""
    source = sealed_read(previous.ROOT / "stages.json")
    cases = {}
    seen = set()
    for name, ref in sorted(source["tasks"].items()):
        if ref["prompt"] in seen:
            continue
        original, rows = previous._public(ref["release"], ref)
        alternate = (folder / f"{name}.txt").read_text()
        if not alternate.strip() or alternate.strip() == original.strip():
            raise ValueError("Expected a distinct alternate text")
        seen.add(ref["prompt"])
        for variant, text in (("original", original), ("independent", alternate)):
            cases[f"{name}/{variant}"] = (ref["release"], text, rows)
    if len(cases) != 16:
        raise ValueError("Unexpected evaluation cohort")
    return cases


def batch(root: Path, folder: Path, step: str) -> dict:
    """Bind the second stage to the actual responses of the first."""
    first = {}
    context = None
    if step == "bindings":
        prior = batch(root, folder, "reading")
        first = complete(root / "reading")
        context = content_hash([prior, first])
    elif step != "reading":
        raise ValueError("Unknown stage")
    calls, tasks = {}, {}
    for key, (release, text, rows) in pairs(folder).items():
        if step == "reading":
            requests = {"reading": reader.reading(text, rows)}
        else:
            reply = first.get(prior["tasks"][key]["calls"]["reading"])
            requests = reader.bindings(text, rows, reply) if reply else {}
        record = tasks[key] = {
            "release": release,
            "prompt": content_hash(text),
            "training": content_hash(rows),
            "calls": {},
        }
        for role, packet in requests.items():
            label = f"p{len(calls):02}"
            record["calls"][role] = label
            calls[label] = packet
    plan = transport.prepare(root / step, calls) if calls else {}
    return sealed_write(
        root / step / "index.json",
        {
            "protocol": "hybrid-public-v1",
            "tasks": tasks,
            "context": context,
            "requests": plan.get("sha256"),
        },
    )


def complete(path: Path) -> dict:
    statuses = transport.audit(path)
    if any(v["status"] not in ("valid", "invalid") for v in statuses.values()):
        raise ValueError("Incomplete batch. Check Slurm and receipt status.")
    return transport.responses(path)


def follow(root: Path, folder: Path, deadline: float) -> None:
    """Follow an already submitted reading. Submit at most one binding batch."""
    if not (root / "reading" / "index.json").exists():
        raise ValueError("Submit the reading first")
    with _lock(root):
        for stage in ("reading", "bindings"):
            index = batch(root, folder, stage)
            path = root / stage
            if not index["requests"]:
                return
            statuses = transport.audit(path)
            if len(statuses) > (16 if stage == "reading" else 48):
                raise ValueError("Over budget")
            if any(s["status"] in ("pending", "reserved") for s in statuses.values()):
                intent = path / "follow.json"
                if stage == "bindings" and not intent.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Resume with the same folder")
                    sealed_write(intent, {"index": index["artifact_sha256"]})
                    try:
                        transport.remote(path, "submit")
                    except subprocess.CalledProcessError as exc:
                        if exc.returncode != 75:
                            raise
                controller.wait_until_complete(path, deadline)
                transport.remote(path, "fetch")
            print(stage, len(complete(path)), "valid", flush=True)


def finish(root: Path, folder: Path, deadline: float) -> None:
    """Wait for an earlier controller, resume remaining work, then score locally."""
    from scripts import report_prose_reader as report
    from scripts import score_prose_reader as evaluation

    if not (root / "reading" / "index.json").is_file():
        raise ValueError("Submit the reading first")
    # Do not poll the scheduler in parallel with another controller. Recheck
    # receipts under the normal exclusive lock once the current owner exits.
    with (root / ".lock").open("a") as file:
        while True:
            try:
                fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Controller still active") from None
                time.sleep(30)
    follow(root, folder, deadline)
    evaluation.score(root, folder)
    print(report.render(root, folder, report.REFERENCE))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["reading", "bindings", "follow", "finish"])
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--folder", type=Path, default=REWRITES)
    args = cli.parse_args()
    if args.step in ("follow", "finish"):
        controller_action = follow if args.step == "follow" else finish
        controller_action(args.root, args.folder, time.monotonic() + 24 * 3600)
        raise SystemExit(0)
    index = batch(args.root, args.folder, args.step)
    print(
        index["artifact_sha256"],
        sum(len(v["calls"]) for v in index["tasks"].values()),
        "calls",
    )
