"""Null intervention. Refit the original shortlist through either replacement path."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol, records
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import joint, run, search

from . import design, swap


def verify(origin: Path, decision: dict, proof: dict, job, step: int) -> dict:
    """Recompute the entire affected suffix, even for identical cards."""
    label = f"expand{step}-ranking"
    rank = ids.read(origin / (label + ".json"), decision["receipts"][label])["value"]
    menu = rank | {"bank": protocol.cards(rank, "bank")}
    initial = decision["prefix"]
    repeat = swap.replace(job, origin, initial, step, menu, "bank", share=False)
    for field in ("grid", "stages", "anchors", "slots"):
        records.same(initial[field], repeat[field], "Unmatched bank replay of " + field)
    actual = joint.apply(job, proof, repeat, job.folder)
    records.same(actual, decision["result"], "Unmatched downstream bank decisions")
    return {
        "outcome": content_hash(actual),
        "slots": len(repeat["slots"]) + len(actual["slots"]),
        "fresh": sum(
            x["tag"].startswith(f"expand{step}") and x["calls"] > 0
            for x in repeat["slots"]
        ),
        "receipts": run.receipts(job.folder),
    }


def _one(dest: Path, name: str, info: dict, pin: str) -> dict:
    root = design.ROOT
    origin, decision, _ = design.case(root, name, info)
    if not decision["result"]:
        return {"reason": decision["reason"]}
    _, _, proof, study = run.case(root / "run", root / "compiled", name, info["ref"])
    seals = []
    for i in range(2):
        folder, key = protocol.assignment(dest / f"round{i}", pin, info["ref"])
        with _lock(folder):
            job = search.Search(study, folder, key, decision["prefix"]["grid"])
            result = verify(origin, decision, proof, job, i)
            seals.append(
                ids.write(
                    folder / "decision.json",
                    {"key": key, "source": decision[ids.DIGEST], "step": i, **result},
                )[ids.DIGEST]
            )
        print(name, i, result["fresh"], flush=True)
    return {"verified": seals}


def audit(dest: Path, workers: int) -> dict:
    primary = design.method()
    roster = design.roster(design.ROOT, primary)
    with _lock(dest):
        pin = locks.pin(
            dest,
            design.experiment(primary, "bank-audit"),
            design.sources("bank_audit", "swap"),
        )
        jobs = {k: (dest, k, v, pin) for k, v in roster.items()}
        result = execute(_one, jobs, workers)
        return ids.write(dest / "verified.json", {"plan": pin, "tasks": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dest", type=Path, default=design.OUTPUT / "bank-audit")
    args = parser.parse_args()
    print(audit(args.dest, args.workers)[ids.DIGEST])
