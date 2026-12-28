"""Replay from the same formal statements and parsed sketches with erased names.

This control runs its own optimizers. A cached prediction is never a substitute
for the fitted result. The prior record is consulted only to check agreement.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.flow_verifier import verify
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import training
from scripts.joint_construction import replay
from scripts.model_discovery import fit, inputs, pipeline
from scripts.verification_feedback import revise

from . import pools, prepare


def erase(source: inputs.Problem, law: dict) -> inputs.Problem:
    """Retain coordinate order and typed formulas. Remove descriptive content."""
    b = source.data.brief
    other, rows = replay.rename(b, source.data.rows)
    data = training.Training.prepare(other, rows)
    sd = {other.keys[y]: law["target_sd"][b.keys[y]] for y in b.y}
    c = source.context
    program = replace(
        c.program,
        lines=tuple(
            replace(line, remaining=tuple("untranslated" for _ in line.remaining))
            for line in c.program.lines
        ),
    )
    context = verify.Context.build(
        data, program, law | {"target_sd": sd}, 0.0, c.pair_cutoff, c.limits
    )
    records = []
    for record in source.records:
        v = {k: record[k] for k in ("seed", "request", "status")}
        if v["status"] == "parsed":
            a = record["answer"]
            v["answer"] = {
                "hypothesis": "opaque",
                "hidden": [z | {"role": "opaque"} for z in a["hidden"]],
                "processes": a["processes"],
            }
        records.append(v)
    return inputs.Problem(data, context, tuple(records), source.identity)


def reproduce(args: tuple):
    public, original, folder, label, key, pin, verify_only = args
    packet, request = prepare.paths(public, key, label)
    problem = erase(
        inputs.load(packet, request), read_seal(packet / "observation.json")
    )
    old = ids.read(original / "result.json", pin)
    config = problem.identity | {"order": "static", "controls": True, "version": 1}
    with _lock(folder):
        plan = locks.pin(folder, config, pipeline.sources())
        if old["inputs"] != problem.identity or old["plan"] != plan:
            raise ValueError("Incompatible source plan")
        initial = fit.start(
            problem, packet, request, folder / "initial", verify=verify_only
        )
        if initial[ids.DIGEST] != old["pool"]:
            raise ValueError(f"First stage changed for {label}/{key}")
        fresh = pipeline.decide(
            problem, initial, folder, plan, True, "static", verify_only
        )
        if any(old[k] != v for k, v in fresh.items()):
            raise ValueError(f"Selection changed for {label}/{key}")
        files = ["assessment.json"]
        for policy, row in fresh["strategies"].items():
            if row["charged"]:
                files.extend(
                    f"{policy}/{f.name}"
                    for f in sorted((original / policy).glob("*.json"))
                )
        for file in files:
            if ids.sha(original / file) != ids.sha(folder / file):
                raise ValueError(f"Recomputed record changed for {label}/{key}/{file}")
        totals = {
            "initial": initial["charged"],
            "distinct_first_stage_fits": initial["computed"],
            "other": sum(row["charged"] for row in fresh["strategies"].values()),
        }
        seal = revise.record(
            folder,
            "comparison",
            {
                "original": pin,
                "source": ids.sha(Path(__file__)),
                "primary": fresh["primary"],
                "matching_files": files,
                "counts": totals,
                "training_only": True,
            },
            verify_only,
        )
    print(label, key, totals, flush=True)
    return f"{label}/{key}", seal


def run(root: Path, pin: str, workers: int = 1, verify: bool = False) -> str:
    """Separate comparison folder. Immutable receipts, including failed starts."""
    public = root / "entry"
    dest = root / "anonymized"
    study = ids.read(root / "training/lock.json", pin)
    roster = prepare.roster(public, study["manifest"])
    jobs = [
        (
            public,
            pools.location(root / "training", m, k),
            pools.location(dest, m, k),
            m,
            k,
            study["cases"][m][k],
            verify,
        )
        for k in sorted(roster)
        for m in prepare.CONDITIONS
    ]
    if verify:
        jobs.reverse()
    with _lock(dest):
        revise.record(
            dest,
            "protocol",
            {
                "input": pin,
                "source": ids.sha(Path(__file__)),
                "mask": ids.sha(Path(replay.__file__)),
            },
            verify,
        )
        with ProcessPoolExecutor(max_workers=workers) as executor:
            records = dict(executor.map(reproduce, jobs))
        return revise.record(
            dest, "manifest", {"training": pin, "cases": records}, verify
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
