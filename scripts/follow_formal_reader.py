"""Finish an already submitted reading, submit the linked questions once and freeze."""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import compile_formal_reader as compiler
from scripts import run_sequence_aces as controller

run = compiler.run
transport = run.old.transport


def _remaining(folder: Path, limit: int, plan: dict) -> list[Path]:
    """Reject a changed batch, provider failures or an unbudgeted expansion."""
    if sum(len(v) for v in plan["map"].values()) > limit:
        raise ValueError("Study call limit exceeded")
    pending = []
    for batch, names in plan["map"].items():
        path = folder / batch
        manifest = transport._load(path)
        if (
            manifest["ordered_sha256"] != plan["order"][batch]
            or names.keys() != manifest["requests"].keys()
        ):
            raise ValueError("Changed request order or identities")
        statuses = {s["status"] for s in transport.audit(path).values()}
        if statuses - {"valid", "invalid", "pending", "reserved"}:
            raise RuntimeError("Provider failed. Retain batch and inspect receipts.")
        if statuses & {"pending", "reserved"}:
            pending.append(path)
    return pending


def collect(folder: Path, plan: dict, deadline: float, *, submit: bool) -> None:
    """Stage one follow-up intent per batch, never repeat an uncertain submission."""
    pending = _remaining(folder, 128 if not submit else 120, plan)
    if submit:
        for path in pending:
            intent = path / "follow.json"
            record = {"plan": plan["artifact_sha256"]}
            if intent.exists():
                if sealed_read(intent)["plan"] != record["plan"]:
                    raise ValueError("Conflicting intent")
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("Resume the same study")
            sealed_write(intent, record)
            try:
                transport.remote(path, "submit")
            except subprocess.CalledProcessError as e:
                if e.returncode != 75:
                    raise
    for path in pending:
        print("Checking", path, flush=True)
        controller.wait_until_complete(path, deadline)
        transport.remote(path, "fetch")
        run.old.prev.earlier.study.cohort.complete(path)


def follow(root: Path, minutes: int) -> None:
    """Reference-free controller. Decisions and preview precede separate scoring."""
    deadline = time.monotonic() + 60 * minutes
    if not (root / "read/plan.json").is_file():
        raise ValueError("Submit the first public reading before following")
    with _lock(root):
        first = run.first(root, run.cases(root))
        collect(root / "read", first, deadline, submit=False)
        tasks, readings, binding = compiler.plan(root)
        collect(root / "bind", binding, deadline, submit=True)
        contract = compiler.freeze(root, tasks, readings, binding)
        print(contract["artifact_sha256"], flush=True)
        print(compiler.documents(root, contract)["artifact_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--minutes", type=int, default=240)
    args = cli.parse_args()
    follow(args.root, args.minutes)
