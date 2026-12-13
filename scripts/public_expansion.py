"""Precompute the finite expansion grid with a common refit for each parent.

The 20B nominations are blind to these results. The grid is an additional
search-cost control. It does not affect the 20B choice or interpretation.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import public_family_extension as ext
from autoformalism.staged_topology import content_hash
from scripts import public_interpretation as pilot
from scripts import run_common_construction as run


def _fit(contract, spec, rows, budget, limits, original):
    """Keep unsuccessful fits and guard failures in the denominator."""
    fit = original if original is not None else ext._refit(spec, rows, budget)
    return ext._assess(contract, spec, fit, rows, np.array(limits))


def _arm(args):
    root, label, upstream, params = args
    arm = run.cache.checkpoint(root / "arms", label, upstream, partial(_fit, *params))
    print(label, arm["audit"]["nmse"], arm["audit"]["reasons"], flush=True)


def menu(root: Path) -> tuple[dict, list]:
    """Assemble only training inputs. Deduplicate identical refits across choices."""
    _, trials, index = pilot.packets()
    baseline = sealed_read(pilot.REFERENCE / "plan.json")["settings"]
    models = sealed_read(pilot.REFERENCE / "training_models.json")["models"]
    registry = {
        "protocol": "public-family-grid-1",
        "source": _source_identity(),
        "launcher": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "packets": content_hash(trials),
        "baseline": index["baseline"],
        "fit": run.base.BUDGET,
        "runtime": run.inputs(suite=True)[0]["runtime"],
        "tasks": {},
    }
    args = []
    for task, meta in index["tasks"].items():
        if "expansion" not in meta:
            continue
        label = meta["expansion"]
        contract = baseline["inputs"][task]["contract"]
        rows = run.base.events(run.base.PUBLIC / baseline["releases"][task], "train")
        original, fit = ext._parent(models[meta["incumbent"]], None, rows)
        curves = gates.replay(original, fit, rows, "train", contract)["curves"]
        limit = np.maximum(1.1 * ext._losses(curves, fit["scales"]), 0.01**2)
        trial = trials[label]
        candidates = {
            f"{kind}_{i}": {"source": driver, "kind": kind}
            for i, driver in enumerate(sorted(trial["drivers"]))
            for kind in ("sin", "gaussian", "tanh")
        }
        registry["tasks"][task] = {"candidates": candidates, **meta}
        for key in ["original", "refit", *candidates]:
            spec = (
                ext.extend(original, trial, candidates[key])
                if key in candidates
                else original
            )
            params = (
                contract,
                spec,
                rows,
                run.base.BUDGET,
                limit.tolist(),
                fit if key == "original" else None,
            )
            args.append((root, f"{label}-{key}", params))
    identity = content_hash(registry)
    return registry, [(d, k, content_hash([identity, k]), p) for d, k, p in args]


def select(arms: dict, candidates: dict, reply: dict | None) -> dict:
    """Require the same gate and material gain for one nomination and the grid."""
    original, refit = (arms[k]["audit"] for k in ("original", "refit"))
    if original["reasons"]:
        raise ValueError("Original no longer qualified")
    simpler = (
        "refit"
        if not refit["reasons"] and refit["nmse"] < original["nmse"] * (1 - 1e-9)
        else "original"
    )
    eligible = sorted(
        (arms[k]["audit"]["nmse"], k)
        for k in candidates
        if not arms[k]["audit"]["reasons"]
    )
    cutoff = 0.95 * arms[simpler]["audit"]["nmse"]
    passed = [k for err, k in eligible if err < cutoff]
    proposal = None
    if reply and reply["kind"] != "none":
        proposal = next(k for k, v in candidates.items() if v == reply)
    return {
        "matched_refit": simpler,
        "nominated": proposal,
        "qualified": len(eligible),
        "improvements": passed,
        "grid": passed[0] if passed else simpler,
        "single": (proposal if proposal in passed else simpler)
        if proposal
        else "original",
    }


def grid(root: Path, workers: int = 0) -> tuple[dict, dict]:
    """Only workers>0 starts fits. Reading a grid verifies all sealed receipts."""
    with _lock(root):
        registry, jobs = menu(root)
        plan = sealed_write(root / "plan.json", registry)
        if workers:
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(_arm, jobs))
        groups, hashes = {}, {}
        for _, key, upstream, _ in jobs:
            row = sealed_read(root / "arms" / f"{key}.json")
            if row["upstream"] != upstream:
                raise ValueError("Expansion fit differs from plan")
            label, name = key.split("-", 1)
            groups.setdefault(label, {})[name] = row["result"]
            hashes[key] = row["artifact_sha256"]
        result = {
            "plan": plan["artifact_sha256"],
            "receipts": hashes,
            "decisions": {
                task: select(groups[item["expansion"]], item["candidates"], None)
                for task, item in registry["tasks"].items()
            },
        }
        if not workers and not (root / "frozen.json").exists():
            raise ValueError("Grid has not been frozen")
        return sealed_write(root / "frozen.json", result), groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=5)
    args = cli.parse_args()
    pilot.prepare(args.root)
    print(grid(args.root / "grid", args.workers)[0]["artifact_sha256"])
