"""Repeat adaptive revision while hiding only the new shape tests from decisions."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, protocol, records
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import audit, policy, predict, run, shapes

PLAN = Path("docs/PHASE_C_PROTECTION_ABLATION.md")


class Control(shapes.Study):
    """Keep every feature for reporting. Give the search no new shape flags."""

    def report(self, model, curve):
        return super().report(model, curve) | {"shapes": []}


def measure(study, control, proof, result):
    """Count hidden features on the final model only after finishing the search."""
    if result["status"] != "assessed":
        return {"status": result["status"], "reason": result["reason"]}
    requests = [inputs(r) for r in study.rows]
    option = result["stages"]["final"]
    rule = predict.rule(result, "final")
    replay = audit._check(control, proof, requests, option, rule, result["grid"])
    records.same(result["final_graph"], replay["graph"], "Different comparison graph")
    team, _ = predict.bind(study.record, rule, proof, requests)
    full = replace(study, team=team)
    independent = full.review(option["model"], result["grid"])
    if result["recovery"]["outcome"] in ("refit_repaired", "graph_repaired"):
        coarse = numeric.replay(team, option["model"], result["grid"]["check"])
        pair = policy.match(
            full.report(option["model"], coarse), result["recovery"]["focus"]
        )
        independent.update(coarse_adequate=pair["adequate"], coarse_pair=pair)
    r = independent["report"]
    records.same(
        independent | {"report": r | {"shapes": []}},
        option["review"],
        "Control differs beyond shape tests",
    )
    return {
        "status": "assessed",
        "report": r,
        "rule": rule,
        "agreement_sd": replay["metrics"]["agreement_sd"],
        "parent": result["stages"]["parent"]["model"],
        "effort": result["effort"],
        "cost": list(policy.cost(option)),
        "outcome": result["recovery"]["outcome"],
        "choice": option["id"],
        "equations": replay["equations"],
    }


def _one(root, public, name, ref, pin):
    # A comparison worker receives the original training parent and has no need
    # for the primary winners or trajectories produced during the primary study.
    _, _, proof, study = run.case(root, public, name, ref)
    folder, key = protocol.assignment(root / "comparison", pin, ref)
    with _lock(folder):
        if (folder / "decision.json").exists():
            run.check_folder(folder, key)
        if study is None:
            trial = {"status": "unchanged", "reason": "unavailable_equation_adapter"}
            result = trial
        else:
            control = Control(**vars(study))
            trial = run.select(control, proof, folder, key)
            result = measure(study, control, proof, trial)
        document = locks.plain(
            {
                "key": key,
                "trial": trial,
                "receipts": run.receipts(folder),
                "result": result,
            }
        )
        record = sealed_write(folder / "decision.json", document)
    print("control", name, result.get("choice"), flush=True)
    return record["artifact_sha256"]


def identity():
    return {
        "tools": audit.identity(),
        "procedure": run.identity("ablation"),
        "design": content_hash(PLAN.read_text()),
    }


def compare(root: Path, public: Path, workers: int):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    refs, primary = run.roster(root)
    out = root / "comparison"
    cold.separate(out, [public])
    with _lock(out):
        code = identity()
        pin = locks.pin(out, {"primary": primary["artifact_sha256"]}, code)
        tasks = execute(
            _one, {k: (root, public, k, r, pin) for k, r in refs.items()}, workers
        )
        if code != identity() or (refs, primary) != run.roster(root):
            raise ValueError("Comparison or its inputs changed")
        return sealed_write(out / "manifest.json", {"plan": pin, "tasks": tasks})


def read(root, refs, primary):
    out = root / "comparison"
    pin = cold.check_plan(out, {"primary": primary["artifact_sha256"]}, identity())
    registry = sealed_read(out / "manifest.json")
    if registry["plan"] != pin or registry["tasks"].keys() != refs.keys():
        raise ValueError("Changed comparison roster")
    rows = {}
    for name, ref in refs.items():
        folder, key = protocol.assignment(out, pin, ref)
        check = run.check_folder(folder, key, registry["tasks"][name])
        rows[name] = check["result"]
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(compare(args.root, args.public, args.workers)["artifact_sha256"])
