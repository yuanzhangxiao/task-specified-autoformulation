"""Prospective training-only decisions with one policy for every graph and fold."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.discovery_checks import MEAN_LIMIT
from autoformalism.staged_topology import content_hash
from scripts import run_integrated_training as engine

ROOT = Path("output/joint-training-20261217")
TASKS = ("t2-easy", "t2-hard", "cstr-hard", "cstr-easy", "basin")
POLICY = {
    "protocol": "joint-rehearsal-1",
    "parents": 2,
    "calls": 1500,
    "retry_ceiling": 500,
    "folds": 4,
    "order": "round-robin sorted by SHA256 of event identifier",
    "assignment_seed": "whole-event-1",
    "admission": "mechanisms, numerical checks, active identified effects",
    "contrast_tolerance": "conditional exclusion, diagnostic for approximation",
    "forecast": {
        "mean_nmse_at_most": MEAN_LIMIT,
        "loss": "exclude initial, fitting SD per target, average events equally",
        "reference": "persistence, no worse on each target and better on one",
        "coverage": "every held event and a selected all-training decision",
        "refit": "single winner per fold chosen before scoring, no reselection",
    },
}


def splits(names: list[str]) -> dict[str, list[str]]:
    """The partition sees identifiers only. Every event is omitted exactly once."""
    if (
        len(names) < POLICY["folds"]
        or len(set(names)) != len(names)
        or any(not n.startswith("train_") for n in names)
    ):
        raise ValueError("Need unique training identifiers and enough whole events")
    order = sorted(
        names, key=lambda n: (content_hash([POLICY["assignment_seed"], n]), n)
    )
    return {
        "full": [],
        **{
            f"fold-{i}": sorted(order[i :: POLICY["folds"]])
            for i in range(POLICY["folds"])
        },
    }


def plan(tasks: tuple[str, ...] = TASKS, *, guarded: bool = False) -> dict:
    """Register training data, code, folds and assessment before any fit."""
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("Distinct tasks required")
    cases = {}
    for name in tasks:
        _, _, data = engine._input(name, [])
        cases[name] = {"data": data, "splits": splits(data["events"])}
    return {
        "policy": (POLICY | {"protocol": "guarded-joint-rehearsal-1", "guarded": True})
        if guarded
        else POLICY,
        "implementation": engine._identity(),
        "launcher": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": cases,
    }


def _one(job):
    root, name, fold, omit, guarded = job
    print("Start", name, fold, flush=True)
    decision = engine.run(
        root / name / fold,
        name,
        limit=POLICY["parents"],
        calls=POLICY["calls"],
        omit=tuple(omit),
        joint=True,
        guarded=guarded,
    )
    print(
        "Done",
        name,
        fold,
        decision["status"],
        decision.get("reason"),
        decision.get("nmse"),
        decision["work"]["search_calls"],
        flush=True,
    )
    return f"{name}/{fold}", decision["artifact_sha256"]


def run(
    root: Path,
    workers: int = 1,
    tasks: tuple[str, ...] = TASKS,
    *,
    guarded: bool = False,
):
    """Complete all fits and lock decisions before making any omitted forecasts."""
    with _lock(root):
        manifest = sealed_write(root / "plan.json", plan(tasks, guarded=guarded))
        jobs = [
            (root, n, f, omit, guarded)
            for n in tasks
            for f, omit in manifest["cases"][n]["splits"].items()
        ]
        if workers == 1:
            decisions = dict(map(_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                decisions = dict(pool.map(_one, jobs))
        if content_hash(plan(tasks, guarded=guarded)) != manifest["artifact_sha256"]:
            raise ValueError("Rehearsal input changed")
        return sealed_write(
            root / "completed.json",
            {
                "plan": manifest["artifact_sha256"],
                "decisions": decisions,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--guarded", action="store_true")
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    args = cli.parse_args()
    if args.guarded and not args.root:
        cli.error("--guarded requires a separate --root")
    print(run(args.root or ROOT, args.workers, guarded=args.guarded)["artifact_sha256"])
