"""Prespecify identifier-only omissions and prepare guarded training checkpoints."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_locks, orion_training

SEED = "orion-whole-event-2"


def complements(ids: list[str]) -> dict[str, list[str]]:
    """Return four disjoint omissions and one all-training fit."""
    if len(ids) < 4 or len(ids) != len(set(ids)):
        raise ValueError("Need four or more unique events")
    ordered = sorted(ids, key=lambda event: (content_hash([SEED, event]), event))
    return {"full": [], **{f"fold-{i}": sorted(ordered[i::4]) for i in range(4)}}


def files(directory: Path) -> tuple[Path, Path]:
    """Only public training and prose are allowed."""
    prompt = directory / "proposer_prompt.txt"
    source = directory / "train.json"
    if any(p.is_symlink() for p in (directory, prompt, source)):
        raise ValueError("Unexpected link in release")
    return prompt, source


def register(root: Path, directories: list[Path], parents: int, calls: int) -> dict:
    """Bind the comparison to unopened-by-fit complements before any search."""
    cases = {}
    policy = orion_training.joint._policy(parents, calls, joint=True, guarded=True)
    for directory in directories:
        prompt, _source = files(directory)
        text = prompt.read_text()
        rows = orion_training.public_rows(
            text, orion_training.joint.intake.public.events(directory, "train")
        )
        ids = [row["trajectory_id"] for row in rows]
        label = content_hash([text, ids])[:16]
        if label in cases:
            raise ValueError("Duplicate panel identity")
        cases[label] = {
            "prompt": content_hash(text),
            "folds": {
                name: {
                    "hold": omitted,
                    "train": sorted(set(ids) - set(omitted)),
                    "sha256": content_hash(
                        [r for r in rows if r["trajectory_id"] not in omitted]
                    ),
                }
                for name, omitted in complements(ids).items()
            },
        }
    if not cases:
        raise ValueError("Empty comparison")
    return sealed_write(
        root / "panel.json",
        {
            "cases": cases,
            "seed": SEED,
            "policy": policy,
            "code": content_hash(Path(__file__).read_text()),
            "reader": content_hash(Path(matched_locks.__file__).read_text()),
            "training": orion_training._identity(None),
        },
    )


def jobs(root: Path, directories: list[Path], panel: dict) -> list[tuple]:
    """Schedule by public file size only. No fold score enters scheduling."""
    cases = panel["cases"]
    if len(cases) != len(directories):
        raise ValueError("Different panel length")
    result = []
    for directory in sorted(directories, key=lambda p: -files(p)[1].stat().st_size):
        prompt, _ = files(directory)
        key = content_hash(prompt.read_text())
        (label,) = [k for k, v in cases.items() if v["prompt"] == key]
        for name, split in sorted(cases[label]["folds"].items()):
            result.append(
                (
                    root / label / name,
                    directory,
                    key,
                    split,
                    panel["policy"]["max_parents"],
                    panel["policy"]["calls_per_start"],
                )
            )
    if len({job[0] for job in result}) != len(result):
        raise ValueError("Duplicate job")
    return result


def inputs(job: tuple) -> tuple[str, list[dict]]:
    """Decode exactly the training rows requested for the current call."""
    _, directory, key, split, *_ = job
    prompt, source = files(directory)
    text = prompt.read_text()
    rows = matched_locks._subset(source, split["train"])
    if content_hash(text) != key or content_hash(rows) != split["sha256"]:
        raise ValueError("Training complement changed")
    return text, rows


def timed(root: Path, stage: str, run) -> dict:
    """Separate first-execution timings from reproducible scientific receipts."""
    start, cpu = time.monotonic(), time.process_time()
    result = run()
    path = root / f"{stage}-timing.json"
    if path.exists():
        if sealed_read(path)["result"] != result["artifact_sha256"]:
            raise ValueError("Timing belongs to another result")
    else:
        sealed_write(
            path,
            {
                "result": result["artifact_sha256"],
                "seconds": time.monotonic() - start,
                "cpu_seconds": time.process_time() - cpu,
            },
        )
    return result


def _prepare(job: tuple) -> str:
    folder, _, _, _, parents, calls = job
    prompt, rows = inputs(job)
    run = partial(
        orion_training.prepare, folder, prompt, rows, parents=parents, calls=calls
    )
    result = timed(folder, "joint", run)
    print(folder, result["work"], flush=True)
    return result["artifact_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parents", type=int, default=2)
    parser.add_argument("--calls", type=int, default=1500)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    with orion_training.joint._lock(args.root):
        panel = register(args.root, args.directories, args.parents, args.calls)
        pending = jobs(args.root, args.directories, panel)
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(_prepare, pending))
        sealed_write(
            args.root / "joint.json",
            {
                "panel": panel["artifact_sha256"],
                "decisions": {
                    str(j[0].relative_to(args.root)): r
                    for j, r in zip(pending, results, strict=True)
                },
            },
        )


if __name__ == "__main__":
    main()
