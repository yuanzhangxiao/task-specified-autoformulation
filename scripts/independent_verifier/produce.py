"""Emit only public training packets. Run by filename in the pinned checkout."""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import asdict
from pathlib import Path

REVISION = "3c30bcdabbbdcf13a5db94d9a079a63c1bc34033"
SEED = 20261225  # Published development draw, unrelated to the private evaluation seed.


def guard() -> None:
    """Require the delivered benchmark sources before importing its generator."""
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
        text=True,
    )
    if revision != REVISION or status.strip():
        raise ValueError("Use the unmodified development release")


def build(root: Path, originals: Path) -> None:
    """Write the private index separately from the anonymous learner directories."""
    guard()
    from autoformalism.benchmarks.expansion import grid, release
    from autoformalism.benchmarks.expansion.events import training
    from autoformalism.benchmarks.expansion.simulate import integrate
    from scripts.benchmark_expansion import package

    from autoformalism.benchmarks.audited_release import seal

    runs, tasks = {}, {}
    for c in grid.load():
        design = grid.SYSTEMS[c.system]
        key = (c.system, c.law)
        if key not in runs:
            events = training(design)
            if not events or any(e.split != "train" for e in events):
                raise ValueError("Only training events may enter")
            runs[key] = integrate(design, c.law, events)
        packet = package.learner_packet(c, runs[key], SEED)
        if release.training_data(packet).name != "train":
            raise ValueError("Wrong split")
        folder = release.write_learner(root / "packets", packet)
        if c.primary and release.read_learner(originals / folder.name) != packet:
            raise ValueError("Primary packet differs from delivered release")
        if folder.name in tasks:
            raise ValueError("Duplicate acquisition")
        tasks[folder.name] = asdict(c) | {
            "files": {p.name: release.file_sha256(p) for p in sorted(folder.iterdir())}
        }
    seal(
        root / "design.json",
        {
            "source": REVISION,
            "grid": grid.GRID_SHA256,
            "seed": SEED,
            "builder": release.file_sha256(Path(__file__)),
            "packets": tasks,
        },
    )
    print(len(tasks), "training packets", release.file_sha256(root / "design.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--originals", type=Path, default=Path("output/primary-packets")
    )
    args = parser.parse_args()
    build(args.root, args.originals)
