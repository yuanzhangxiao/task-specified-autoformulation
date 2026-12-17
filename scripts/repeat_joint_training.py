"""Reconstruct each all-training decision in an independent checkpoint directory."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import run_joint_rehearsal as study


def repeat(root: Path, clean: Path, workers: int) -> None:
    """Use the same sealed task list and compute policy. Never read previous fits."""
    if root.resolve() == clean.resolve():
        raise ValueError("Expected independent directories")
    plan = sealed_read(root / "plan.json")
    if content_hash(study.plan()) != plan["artifact_sha256"]:
        raise ValueError("Study has changed")
    jobs = [(clean, task, "full", []) for task in study.TASKS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rebuilt = dict(pool.map(study._one, jobs))
    for name, key in rebuilt.items():
        a, b = root / name, clean / name
        if sealed_read(a / "decision.json")["artifact_sha256"] != key:
            raise ValueError(f"Decision changed in {name}")
        for path in (a, b):
            if (path / "model.json").exists() != (
                sealed_read(path / "decision.json")["status"] == "selected"
            ):
                raise ValueError("Model publication differs")
        if (a / "model.json").exists() and (a / "model.json").read_bytes() != (
            b / "model.json"
        ).read_bytes():
            raise ValueError(f"Model changed in {name}")
        print("Verified", name, key)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    cli.add_argument("--clean", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = cli.parse_args()
    repeat(args.root, args.clean, args.workers)
