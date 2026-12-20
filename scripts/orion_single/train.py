"""Fit original v4 independently on public single-event complements."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import plateau
from scripts.graph_extrapolation.train import execute
from scripts.graph_release import locks, release
from scripts.orion_cycles import model
from scripts.orion_grouped import cold


def identity():
    return {
        "upstream": cold.identity(),
        "script": content_hash(Path(__file__).read_text()),
        "package": content_hash(Path(__file__).with_name("__init__.py").read_text()),
    }


def complements(rows):
    """Use stable IDs only to address packets. Do not encode omitted outcomes."""
    keys = [row["trajectory_id"] for row in rows]
    if (
        len(set(keys)) != len(keys)
        or len(keys) < 3
        or any(not re.fullmatch("[A-Za-z0-9_-]+", k) for k in keys)
    ):
        raise ValueError("Distinct portable event identifiers required")
    return {k: [r for r in rows if r["trajectory_id"] != k] for k in keys}


def roster(public: Path):
    """Evaluate contract eligibility independently on each retained set."""
    text, rows = release.packet(public)
    work = complements(rows)
    specs = {}
    for key, fit in work.items():
        gate, _ = cold.scope(text, fit)
        specs[key] = {
            "training": content_hash(fit),
            "mode": gate.get("mode"),
            "exclusion": gate.get("excluded"),
            "n": len(fit),
        }
    return {
        "prompt": content_hash(text),
        "jobs": specs,
        "policy": model.POLICY,
        "route": "stable",
    }, work


def receipt(root, spec, rows):
    if content_hash(rows) != spec["training"]:
        raise ValueError("Different retained observations")
    if spec["mode"] is None:
        return {"failure": spec["exclusion"]}
    return cold.read(root, rows, "v4")


def _fit(root, key, spec, rows):
    """Numerical workers receive only the assigned retained public rows."""
    since = perf_counter()
    path = root / "fits" / key / "v4"
    if content_hash(rows) != spec["training"]:
        raise ValueError("Changed training set")
    if spec["mode"] == "whole":
        model.comparison(rows, checkpoint=path)
    elif spec["mode"] == "segment":
        plateau.solve(path, cold.KINDS["v4"], rows)
    elif spec["mode"] is not None:
        raise ValueError("Unknown eligibility route")
    item = receipt(path, spec, rows)
    trial = item.get("model", item)
    print(
        key,
        spec["mode"],
        item.get("evaluations"),
        trial.get("training_nmse", trial.get("failure")),
        round(perf_counter() - since, 2),
        flush=True,
    )
    return key, content_hash(item)


def fit(public: Path, root: Path, workers: int):
    cold.separate(root, [public])
    if workers not in (1, 2, 3):
        raise ValueError("Use one to three workers")
    with _lock(root):
        config, work = roster(public)
        code = identity()
        pin = locks.pin(root, config, code)
        print("Single-event fit", pin, len(work), flush=True)
        jobs = [(root, k, config["jobs"][k], rows) for k, rows in work.items()]
        values = execute(_fit, jobs, workers)
        if code != identity() or config != roster(public)[0]:
            raise ValueError("Fitting configuration changed")
        return sealed_write(root / "decisions.json", {"plan": pin, "records": values})


def read(public, root):
    """Validate every upstream provenance key, history and original stable choice."""
    cold.separate(root, [public])
    config, work = roster(public)
    pin = cold.check_plan(root, config, identity())
    sealed = sealed_read(root / "decisions.json")
    items = {
        k: receipt(root / "fits" / k / "v4", config["jobs"][k], rows)
        for k, rows in work.items()
    }
    if sealed["plan"] != pin or sealed["records"] != {
        k: content_hash(item) for k, item in items.items()
    }:
        raise ValueError("Changed single-event receipt")
    return sealed["artifact_sha256"], work, items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    print("decisions", fit(args.public, args.root, args.workers)["artifact_sha256"])
