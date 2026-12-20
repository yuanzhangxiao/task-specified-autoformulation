"""Compute cold inner fits. Only numerical fitting rows enter an optimizer process."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements
from scripts.cross_response import parents
from scripts.forecast_all import reference
from scripts.graph_release import locks, release
from scripts.orion_cycles import model as cycle
from scripts.orion_feedback.data import prepare, start_evidence
from scripts.orion_selection import phase
from scripts.orion_stability import model as opposing

from . import blocks

FAMILIES = {"v3": opposing, "v4": cycle}
POLICY = {
    "version": "whole-command-selection-1",
    "algorithms": {k: m.POLICY for k, m in FAMILIES.items()},
    "inner": "Three varying command blocks. Constants remain anchors.",
    "choice": "Lower complete mean of group means of post-start fitting-variance "
    "normalized squared errors. Break ties by original risk then version.",
    "eligibility": "Qualified outer fit. Complete predictions on all inner groups.",
    "scope": "One signed input and target, shared hidden preparation.",
}


def identity():
    """Pin the cold fitting stage independently of reporting and aggregation."""
    modules = [
        orion_complements,
        parents,
        reference,
        reference.language,
        reference.joint.prose_reader,
        release,
        release.orion_training,
        release.panel,
        blocks,
    ]
    return (
        cycle.identity()
        | opposing.identity()
        | {m.__name__: content_hash(Path(m.__file__).read_text()) for m in modules}
        | {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(__file__).with_name("__init__.py"))
        }
    )


def read(path: Path, rows: list[dict], family: str):
    """Read a sealed optimizer receipt without invoking training or repairing files."""
    m = FAMILIES[family]
    saved = sealed_read(path / "plan.json")
    expected = locks.plain(
        {
            "config": {"training": content_hash(rows), "policy": m.POLICY},
            "code": m.identity(),
            "source": _source_identity(),
            "runtime": _runtime(),
            "training_only": True,
        }
    )
    record = sealed_read(path / "comparison.json")
    result = record["value"]
    if (
        saved["artifact_sha256"] != content_hash(expected)
        or record["plan"] != saved["artifact_sha256"]
        or result["training"] != content_hash(rows)
    ):
        raise ValueError("Different optimizer, runtime or fitting subset")
    m.verify_history(path, result)
    src, target, s, raw = prepare(rows)
    events, signs = phase._oriented(raw)
    turns = [phase._turns(e.y) for e in events if (e.u == e.u[0]).all()]
    primary = m._export(
        result, "stable", src, target, s, signs, turns, start_evidence(events)
    )
    if primary != result["models"]["stable"]:
        raise ValueError("Unverified autonomous model")
    return {
        "receipt": record["artifact_sha256"],
        "evaluations": result["evaluations"],
        "model": primary,
    }


def design(rows):
    """Make inner fitting tasks without splitting command groups."""
    p = blocks.partition(rows)
    work = {}
    ordered = []
    for group in p["blocks"]:
        fit = blocks.problem(blocks.complement(rows, group))
        key = content_hash(fit)
        if key in work:
            raise ValueError("Repeated inner fitting subset")
        work[key] = fit
        ordered.append(key)
    return {**p, "problems": ordered, "training": content_hash(rows)}, work


def _job(job):
    root, key, rows, family = job
    if content_hash(rows) != key:
        raise ValueError("Unexpected inner fit input")
    path = root / key / family
    start = time.perf_counter()
    FAMILIES[family].comparison(rows, checkpoint=path)
    item = read(path, rows, family)
    print(
        key[:10],
        family,
        "n",
        len(rows),
        "calls",
        item["evaluations"],
        "seconds",
        round(time.perf_counter() - start, 2),
        flush=True,
    )
    return key, family, item["receipt"]


def train(root: Path, work: dict, workers: int):
    """No initialization or screening from a larger set. Resume the same tasks only."""
    if workers not in (1, 2, 3, 4):
        raise ValueError("Choose one to four workers")
    jobs = [(root, k, rows, f) for k, rows in sorted(work.items()) for f in FAMILIES]
    if workers == 1:
        done = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(_job, jobs))
    return {k: {f: s for i, f, s in done if i == k} for k in work}


def panel_design(paths):
    cases = parents.manifest(paths)
    designs = {}
    work = {}
    for path in paths:
        designs[path.name] = {}
        for key, fold in cases[path.name].items():
            prompt, rows = parents.complement(path, fold)
            src, target, *_ = prepare(rows)
            roles = reference.roles(prompt, rows)
            if (
                roles["domains"].get(target)
                not in (None, "unrestricted", "unspecified")
                or src not in roles["permitted"][target]
            ):
                raise ValueError("Unsupported public contract")
            d, tasks = design(rows)
            designs[path.name][key] = d
            for i, values in tasks.items():
                if i in work and values != work[i]:
                    raise ValueError(
                        "Different numerical inner tasks with the same digest"
                    )
                work[i] = values
    return cases, designs, work


def config(paths):
    cases, designs, work = panel_design(paths)
    return {"public": cases, "designs": designs, "policy": POLICY}, work


def run(root, paths, workers):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Use separate work and packet directories")
    with _lock(root):
        plan, work = config(paths)
        pin = locks.pin(root, plan, identity())
        print("inner plan", pin, "cold pairs", len(work), flush=True)
        receipts = train(root / "fits", work, workers)
        if pin != locks.pin(root, config(paths)[0], identity()):
            raise ValueError("Modified numerical run")
        return sealed_write(root / "complete.json", {"plan": pin, "records": receipts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", type=Path, nargs="+")
    args = parser.parse_args()
    print("complete", run(args.root, args.public, args.workers)["artifact_sha256"])


if __name__ == "__main__":
    main()
