"""Copy a completed prefix after a confirmed time limit. Never retry a reply."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import propose, worker


def copy(
    source: Path,
    destination: Path,
    job: str,
    state: str,
    *,
    stage: Callable[[Path, dict], object] = propose.stage,
) -> dict:
    """Require a terminal interruption and a valid prefix of this exact plan."""
    if state not in {"TIMEOUT", "PREEMPTED", "NODE_FAIL"} or not job.isdecimal():
        raise ValueError("Need the accounting state for an interrupted job")
    plan = json.loads((source / "plan.json").read_text())
    if (source / "worker.py").read_bytes() != Path(worker.__file__).read_bytes():
        raise ValueError("Different worker")
    log = source / "calls.jsonl"
    rows = worker.receipts(log, plan)
    order = [k for k, _ in worker.requests(plan)]
    if order[: len(rows)] != list(rows):
        raise ValueError("Only a contiguous checkpoint is resumable")
    # On TERM vLLM can return finish_reason=abort with no final answer.
    # The next localhost connection then fails immediately. Preserve even a
    # malformed answer, a length stop or an abort containing any final text.
    completed = len(rows)
    if completed:
        last = rows[order[completed - 1]]
        lost = (
            last["status"] == "provider_error"
            and last.get("class") in {"ConnectionResetError", "ConnectionRefusedError"}
            and last.get("content") is None
        )
        if last["status"] == "reserved" or lost:
            completed -= 1
    if completed:
        prev = rows[order[completed - 1]]
        if (
            prev["status"] == "responded"
            and prev.get("finish") == "abort"
            and prev.get("content") is None
        ):
            completed -= 1
    pending = order[completed : len(rows)]
    if any(rows[k]["status"] != "responded" for k in order[:completed]):
        raise ValueError("Provider returned a failure or out-of-order request")
    if completed == len(order):
        raise ValueError("Already complete")
    lines = log.read_bytes().splitlines(keepends=True)
    prior = b"".join(lines[: 2 * completed])
    if destination.exists():
        raise ValueError("New continuation location required")
    stage(destination, plan)
    (destination / "calls.jsonl").write_bytes(prior)
    if worker.receipts(destination / "calls.jsonl", plan) != {
        k: rows[k] for k in order[:completed]
    }:
        raise ValueError("Prefix changed")
    status = {
        "previous": job,
        "sacct": state,
        "preserved": completed,
        "unanswered_reservation": pending,
        "interrupted": {
            k: {
                x: rows[k].get(x)
                for x in ("status", "finish", "class", "seconds", "usage")
            }
            for k in pending
        },
        "remaining": len(order) - completed,
        "previous_log": ids.sha(log),
    }
    (destination / "continuation.json").write_text(
        json.dumps(status, sort_keys=True, indent=2)
    )
    return status


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("job")
    cli.add_argument("state")
    opts = cli.parse_args()
    print(copy(opts.previous, opts.destination, opts.job, opts.state))
