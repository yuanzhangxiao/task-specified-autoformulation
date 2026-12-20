"""Fit every fitting complement from a fresh public packet, without results inputs."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import locks

from . import build


def identity():
    return {
        "build": build.identity(),
        "folds": content_hash(Path(parents.__file__).read_text()),
        "driver": content_hash(Path(__file__).read_text()),
    }


def _worker(root, path, label, spec):
    start = time.monotonic()
    text, subset = parents.complement(path, spec)
    decision = build.train(root / path.name / label, text, subset)
    if decision["public"] != spec["public"]:
        raise ValueError("Modified subset")
    return (
        f"{path.name}/{label}",
        decision["artifact_sha256"],
        decision["order"][0],
        round(time.monotonic() - start, 2),
    )


def valid(root, paths):
    if (
        not paths
        or len({p.name for p in paths}) != len(paths)
        or any(
            p.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(p.resolve())
            or p.name in {"", ".", ".."}
            for p in paths
        )
    ):
        raise ValueError("Need distinct packets and independent output directory")


def train(root, paths, workers=1):
    valid(root, paths)
    if workers < 1:
        raise ValueError("Need positive worker count")
    with _lock(root):
        plan = parents.manifest(paths)
        code = identity()
        key = locks.pin(root, plan, code)
        done = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(_worker, root, q, k, v)
                for q in sorted(paths)
                for k, v in sorted(plan[q.name].items())
            ]
            for call in as_completed(jobs):
                name, digest, method, elapsed = call.result()
                done[name] = digest
                print(len(done), len(jobs), elapsed, method, name, flush=True)
        if plan != parents.manifest(paths) or code != identity():
            raise ValueError("Fitting inputs or program changed")
        return sealed_write(root / "decisions.json", {"plan": key, "records": done})


def verify(root, paths):
    valid(root, paths)
    plan = parents.manifest(paths)
    receipt = sealed_read(root / "plan.json")
    lock = sealed_read(root / "decisions.json")
    if (
        receipt["config"] != plan
        or receipt["artifact_sha256"] != lock["plan"]
        or receipt["source"] != _source_identity()
        or receipt["runtime"] != _runtime()
        or receipt["code"] != identity()
    ):
        raise ValueError("Fitting inputs or program differ from locked study")
    seen = {}
    for name, subsets in plan.items():
        for k, v in subsets.items():
            key = f"{name}/{k}"
            r = sealed_read(root / key / "decision.json")
            if r["public"] != v["public"]:
                raise ValueError("Different public subset")
            seen[key] = r["artifact_sha256"]
    if seen != lock["records"]:
        raise ValueError("Missing or changed decisions")
    return lock


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("paths", type=Path, nargs="+")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    train(a.root, a.paths, a.workers)
    print(verify(a.root, a.paths)["artifact_sha256"])
