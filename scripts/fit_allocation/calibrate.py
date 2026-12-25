"""Train policies on past systems, including whole-system exclusion fits."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import train

from . import lattice, planning, profiles

DEVELOPMENT = "5da0833e2b236e144d4b7eb425ad89a914e1cfad4f53d08ca3f50ff05cb89b0c"
HISTORY = "71ffbb57e639cb7f32aaea0b7ff099d0d462589da40973af416c0f0a656ca3fe"
ARMS = ("L", "LF")
FULL = "complete"


def version(*modules) -> dict:
    here = Path(__file__).resolve().parent
    return {
        k: ids.sha(here / f"{k}.py")
        for k in ("market", "profiles", "lattice", "planning", "calibrate", *modules)
    }


def group(x: np.ndarray) -> str:
    """Group all sensors with identical input histories before computing weights."""
    return ids.content_hash(
        [
            x.shape,
            x.dtype.str,
            hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
        ]
    )


def collect(root: Path):
    released, hist = train.open_run(root, DEVELOPMENT, HISTORY)
    entries = {v: [] for v in ARMS}
    assignment = {}
    for key, spec in sorted(released["cases"].items()):
        sample = r.training(root, key, spec)
        row = ids.read(root / "decisions" / f"{key}.json", hist["results"][key])[
            "primary"
        ]
        assignment[key] = group(sample.full.x)
        for v in ARMS:
            for seed in r.SEEDS:
                obs = profiles.Archive(sample, row["D"], row[train.name(v, seed)])
                entries[v].append((assignment[key], lattice.Lattice(obs).world()))
    return assignment, entries


def plan_without(sample, omit):
    rows = [(g, w) for g, w in sample if g != omit]
    groups, worlds = zip(*rows, strict=True)
    return planning.fit(worlds, groups)


def _train(job):
    folder, arm, scope, study, bank, redo = job
    loc = folder / arm / (scope + ".json")
    context = {"version": study, "arm": arm, "omit": scope}
    if loc.exists() and not redo:
        pin = read_json(loc)[ids.DIGEST]
        if ids.read(loc, pin)["context"] != context:
            raise ValueError("Different policy rehearsal")
    else:
        model = plan_without(bank, scope)
        pin = ids.write(loc, {"context": context, "frozen": model})[ids.DIGEST]
    return arm, scope, pin


def calibrate(old: Path, target: Path, workers: int = 1, redo: bool = False) -> str:
    if not 1 <= workers <= 12:
        raise ValueError("Worker count")
    assignment, banks = collect(old)
    groups = sorted(set(assignment.values()))
    if len(groups) != 54 or len(assignment) != 56:
        raise ValueError("Missing calibration systems")
    spec = {
        "design": DEVELOPMENT,
        "training": HISTORY,
        "sources": version(),
        "engine": train.environment(),
        "grouping": assignment,
    }
    study = ids.content_hash(spec)
    jobs = [
        (target, v, g, study, banks[v], redo) for v in ARMS for g in (FULL, *groups)
    ]
    if workers == 1:
        trained = list(map(_train, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            trained = list(pool.map(_train, jobs))
    result = {v: {g: k for a, g, k in trained if a == v} for v in ARMS}
    return ids.write(target / "policies.json", spec | {"results": result})[ids.DIGEST]


def open_policies(folder: Path, pin: str):
    record = ids.read(folder / "policies.json", pin)
    specs = {k: v for k, v in record.items() if k not in ("results", ids.DIGEST)}
    if specs != {
        "design": DEVELOPMENT,
        "training": HISTORY,
        "sources": version(),
        "engine": train.environment(),
        "grouping": record["grouping"],
    }:
        raise ValueError("Calibration or code changed")
    spec_hash = ids.content_hash(specs)
    data = {}
    for arm in ARMS:
        ids.exact(record["results"][arm], {FULL, *record["grouping"].values()})
        data[arm] = {}
        for scope, k in record["results"][arm].items():
            p = ids.read(folder / arm / (scope + ".json"), k)
            if p["context"] != {"version": spec_hash, "arm": arm, "omit": scope}:
                raise ValueError("Different calibration fold")
            data[arm][scope] = p["frozen"]
    return record["grouping"], data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--redo", action="store_true")
    args = cli.parse_args()
    print(calibrate(args.old, args.target, args.workers, args.redo))
