"""Advance a frozen inventory job through two dependent public-only ACES batches."""

from __future__ import annotations

import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import prompt_20b_transport as transport
from scripts import sequence_public_contract as seq

LIMITS = {"inventory": 10, "initialization": 10, "mechanisms": 14}


def remote_status(path: Path) -> str:
    """Read Slurm accounting for the job name bound to this manifest."""
    identity = transport.digest(transport.worker.load_manifest(path))[:8]
    query = (
        f'sacct -X -n -P -S now-7days -u "$USER" --name=af-p20-{identity} '
        "--format=JobIDRaw,State"
    )
    output = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "aces", query],
        text=True,
        timeout=45,
    )
    lines = output.strip().splitlines()
    if not lines:
        return "UNCONFIRMED"
    if len(lines) != 1:
        raise ValueError("Ambiguous Slurm records")
    job, state = lines[0].split("|")[:2]
    if not job.isdigit():
        raise ValueError("Expected one job identifier")
    return state.strip().split()[0]


def wait_until_complete(path: Path, deadline: float) -> None:
    """Never submit a replacement on an ambiguous response or a failed worker."""
    last = None
    while time.monotonic() < deadline:
        try:
            state = remote_status(path)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            state = "UNCONFIRMED"
        if state != last:
            print(datetime.now(UTC).isoformat(), path.name, state, flush=True)
            last = state
        if state == "COMPLETED":
            return
        if state not in {
            "PENDING",
            "RUNNING",
            "CONFIGURING",
            "COMPLETING",
            "UNCONFIRMED",
        }:
            raise RuntimeError(f"Worker ended with {state}")
        time.sleep(90 if state == "PENDING" else 30)
    raise TimeoutError("Resume with the same directory after checking Slurm")


def follow(root: Path, deadline: float) -> None:
    """The inventory must already be submitted. Subsequent intents are idempotent."""
    inventory = root / "inventory" / "index.json"
    if not inventory.exists():
        raise ValueError("An existing inventory job is required")
    with _lock(root):
        for step in seq.STEPS:
            index, _ = seq.stage(root, step)
            path = root / step
            outcomes = transport.audit(path)
            if len(outcomes) > LIMITS[step]:
                raise ValueError("Generation budget exceeded")
            if any(v["status"] in {"pending", "reserved"} for v in outcomes.values()):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Follow-up time elapsed")
                if step != "inventory":
                    intent = path / "follow.json"
                    if not intent.exists():
                        sealed_write(intent, {"index": index["artifact_sha256"]})
                        try:
                            transport.remote(path, "submit")
                        except subprocess.CalledProcessError as exc:
                            if exc.returncode != 75:
                                raise
                wait_until_complete(path, deadline)
                transport.remote(path, "fetch")
                outcomes = transport.audit(path)
            if any(
                v["status"] in {"pending", "reserved", "provider_error"}
                for v in outcomes.values()
            ):
                raise ValueError("Incomplete provider batch")
        seq.review(root)


if __name__ == "__main__":
    from scripts.report_sequence_contract import render

    follow(seq.ROOT, time.monotonic() + 6 * 3600)
    print(render(seq.ROOT))
