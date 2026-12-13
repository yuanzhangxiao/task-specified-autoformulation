"""Compare additional protected fitting with a matched peak-shape challenge."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import peak_recovery_probe as probe
from autoformalism.research import revision_qualification as qualification
from autoformalism.research.revision_search import _bounded
from autoformalism.staged_topology import content_hash
from scripts import assess_revision_recovery as study
from scripts import run_revision_recovery as runner
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-peak-probe-20261212")
SOURCE = runner.ROOT
FROZEN = "2253298faf982731e975406f2a45d14e155fd1b6f98c11cf04a52d265c8d0c6f"
LIMIT = 2000


def identity() -> dict:
    return study.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(probe.__file__))
    }


def _intake() -> tuple:
    """Recover each independent starting vector from its sealed training branch."""
    setup, cohort, tasks, omitted = runner.intake()
    frozen = sealed_read(SOURCE / "frozen.json")
    plan = sealed_read(SOURCE / "assessment-plan.json")
    manifest = sealed_read(SOURCE / "search.json")
    if (
        frozen["artifact_sha256"] != FROZEN
        or frozen["plan"] != plan["artifact_sha256"]
        or plan["code"] != study.identity()
        or plan["search"] != manifest["artifact_sha256"]
        or manifest["plan"] != content_hash(setup)
    ):
        raise ValueError("Different peak probe source")
    cases = {}
    for key, (inputs, saved, _) in cohort.items():
        entry = sealed_read(SOURCE / "fits" / f"{key}.json")
        if entry["artifact_sha256"] != frozen["fits"][key]:
            raise ValueError("Different recovered model")
        row = entry["result"]
        if not row["persistent_early"]:
            continue
        starts = []
        for i, a in enumerate(row["arms"]["continued"]["attempts"]):
            name = f"{key}-{i}"
            branch = sealed_read(SOURCE / "runs" / f"{name}.json")
            if branch["artifact_sha256"] != manifest["runs"][name]:
                raise ValueError("Different recovered start")
            shots = saved["policies"]["protected"][i] + branch["result"]["stages"]
            starts.append(shots[a["retained_stage"]]["parameters"])
        cases[key] = (inputs, row, starts)
    return cases, tasks, omitted


def _trial(case: tuple) -> dict:
    inputs, row, starts = case
    _, item, _ = inputs
    obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
    e = obj.engine
    shaped = probe.PeakObjective(e, item, row["branches"][0]["timing"])
    old = row["arms"]["continued"]
    _, replay = e.replay({"parameters": old["fit"]["parameters"]})
    arms = {"baseline": old}
    details = {}
    for name, objective in (("control", obj), ("shape", shaped)):
        runs = []
        branches = []
        for p in starts:
            x = e.vector(p)
            original = e.units
            try:
                e.units = np.maximum(original, abs(x))
                shot = _bounded(objective, x, True, LIMIT)
            finally:
                e.units = original
            runs.append([{"parameters": p, "calls": 0}, shot])
            b = qualification._arm(objective, item, "protected", [runs[-1]], None)
            branches.append(
                {
                    "passed": b["passed"],
                    "timing": study._timing(inputs, b),
                    "reasons": b["reasons"],
                    "trial": shot,
                }
            )
        fit = qualification._arm(objective, item, "protected", runs, None)
        arms[name] = fit
        baseline_loss = objective.loss(replay["curves"], True)
        decision = study.decision(old | {"loss": baseline_loss}, fit, branches)
        details[name] = {
            **probe.check(old, fit, row["branches"], branches),
            "baseline_loss": baseline_loss,
            "persistent_early": (
                decision["persistent_early"]
                if decision["both_responses_stable"]
                else None
            ),
            "branches": branches,
        }
    return {
        "fit_ids": row["fit_ids"],
        "form": row["form"],
        "parent_id": row["parent_id"],
        "baseline": row["branches"],
        "arms": arms,
        "diagnostics": details,
    }


def _job(args: tuple) -> tuple:
    root, sha, key, case = args
    checkpoint(root / "fits", key, content_hash([sha, key]), partial(_trial, case))
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def run(root: Path, workers: int) -> dict:
    """Record both diagnostic arms before replay on omitted training events."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        cases, tasks, omitted = _intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "peak-neighborhood-probe-1",
                "source": FROZEN,
                "cases": sorted(cases),
                "omitted": omitted,
                "code": identity(),
                "calls": LIMIT,
                "offsets": list(probe.OFFSETS),
                "weight": probe.WEIGHT,
            },
        )
        if (root / "frozen.json").exists() and any(
            not (root / "fits" / f"{k}.json").is_file() for k in cases
        ):
            raise ValueError("Missing peak challenge")
        queue = [(root, plan["artifact_sha256"], k, v) for k, v in cases.items()]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, queue))
        if plan["code"] != identity():
            raise ValueError("Changed source during peak probe")
        frozen = sealed_write(
            root / "frozen.json",
            {
                "plan": plan["artifact_sha256"],
                "fits": fits,
            },
        )
        jobs = {k: case[0] for k, case in cases.items()}
        return study.prior._assess(root, plan, jobs, tasks, dict.fromkeys(jobs), frozen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
