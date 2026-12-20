"""Fit the common pool from public prose and every training event.

The caller knows the directory labels. A constructor receives only a prompt,
validated training rows and an output directory named by the content digest.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import policy
from scripts.graph_gains import driver
from scripts.graph_panel import panel
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold


def identity() -> dict:
    return {
        "version": "complete-training-1",
        "train": policy.identity(),
        "protection": driver.identity(),
        "driver": content_hash(Path(__file__).read_text()),
    }


def manifest(root: Path, paths: list[Path]) -> dict:
    """Bind labels for reporting only. Never treat aliases as replicates."""
    panel.valid(root, paths)
    result = {}
    for path in sorted(paths):
        text, rows = release.packet(path)
        result[path.name] = {
            "public": content_hash([text, rows]),
            "events": [r["trajectory_id"] for r in rows],
            "prompt": content_hash(text),
            "training": content_hash(rows),
        }
    return result


def fitting(root: Path, spec: dict) -> Path:
    return root / "fits" / spec["public"]


def _one(root: Path, text: str, rows: list[dict], key: str) -> dict:
    if key != content_hash([text, rows]):
        raise ValueError("Changed fitting packet")
    fit = policy.train(root, text, rows)
    gains = driver.review(root)
    if fit["public"] != key:
        raise ValueError("Unexpected fitting subset")
    return {"parent": fit["artifact_sha256"], "gains": gains["artifact_sha256"]}


def fit(root: Path, paths: list[Path], workers: int = 1) -> dict:
    if workers < 1:
        raise ValueError("Positive worker count required")
    config = manifest(root, paths)
    start = time.monotonic()
    with _lock(root):
        code = identity()
        key = locks.pin(root, config, code)
        jobs = {}
        done = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for path in sorted(paths):
                spec = config[path.name]
                tag = spec["public"]
                if tag not in jobs:
                    jobs[tag] = pool.submit(
                        _one, fitting(root, spec), *release.packet(path), tag
                    )
            labels = {job: k for k, job in jobs.items()}
            for job in as_completed(labels):
                tag = labels[job]
                done[tag] = job.result()
                print(
                    "fit",
                    len(done),
                    "/",
                    len(jobs),
                    tag[:12],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        if config != manifest(root, paths) or identity() != code:
            raise ValueError("Changed public packets or code")
        return sealed_write(
            root / "roster.json", {"plan": key, "training_only": True, "fits": done}
        )


def verify(root: Path, paths: list[Path]) -> tuple[dict, dict]:
    """Fail closed on any data, code or upstream decision change."""
    config = manifest(root, paths)
    key = cold.check_plan(root, config, identity())
    saved = sealed_read(root / "roster.json")
    if (
        saved["plan"] != key
        or saved["training_only"] is not True
        or set(saved["fits"]) != {d["public"] for d in config.values()}
    ):
        raise ValueError("Incomplete full training roster")
    for row in config.values():
        path = fitting(root, row)
        tag = row["public"]
        choice = sealed_read(path / "selection/choice.json")
        gain = sealed_read(path / driver.FOLDER / "decision.json")
        if choice["public"] != tag or saved["fits"][tag] != {
            "parent": choice["artifact_sha256"],
            "gains": gain["artifact_sha256"],
        }:
            raise ValueError("Changed choice or protected response")
    return saved, config


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("packets", type=Path, nargs="+")
    a = cli.parse_args()
    receipt = fit(a.root, a.packets, a.workers)
    _, rows = verify(a.root, a.packets)
    print(
        receipt["artifact_sha256"],
        len(rows),
        sum(len(q["events"]) for q in rows.values()),
    )


if __name__ == "__main__":
    main()
