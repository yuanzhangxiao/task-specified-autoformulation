"""Reuse the locked assignment, all five policies and the unmodified evaluator."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.orion_reentry import panel as original
from scripts.orion_reentry import train

from . import solver


def _worker(folder, tag, text, rows, prior):
    begin = perf_counter()
    decision = solver.fit(text, rows, checkpoint=folder / tag, prior=prior)
    print(
        tag,
        decision.get("slots", {}).get("automatic"),
        decision.get("rejections", decision.get("abstain")),
        round(perf_counter() - begin, 2),
        flush=True,
    )
    return tag, decision["artifact_sha256"]


def identity():
    return {
        "solver": solver.identity(),
        "prior": train.identity(),
        "prior_panel": content_hash(Path(original.__file__).read_text()),
        "driver": content_hash(Path(__file__).read_text()),
    }


def check_issued(decisions, roster, frozen):
    """Check observed trajectories for held zero histories after every arm is locked."""
    verified = {}
    for tag, records in roster.items():
        included = {}
        for name, q in records.items():
            if any(v != 0 for seq in q["inputs"].values() for v in seq):
                continue
            outputs = frozen["records"][tag][name]["values"]
            if "predicted" not in outputs["original"]:
                raise ValueError("Cannot verify the original zero-command forecast")
            for slot, export in decisions[tag]["models"].items():
                if outputs[slot] != outputs["original"]:
                    raise ValueError("Counterfactual zero-command drift")
                if export["scales"] != decisions[tag]["models"]["original"]["scales"]:
                    raise ValueError("Changed normalization")
            included[name] = {"identical": sorted(decisions[tag]["models"])}
        verified[tag] = included
    return verified


def run(a):
    jobs = train.roster(a)
    with _lock(a.root):
        code = identity()
        create = a.stage == "fit"
        plan = (locks.pin if create else cold.check_plan)(
            a.root, {"upstream": train.config(jobs), "policy": solver.POLICY}, code
        )
        if create:
            print("locked", plan, flush=True)
            work = [
                (a.root / "fits", tag, text, rows, p)
                for tag, (text, rows, p, _, _) in jobs.items()
            ]
            results = execute(_worker, work, a.workers)
            if identity() != code:
                raise ValueError("Changed policy")
            return sealed_write(
                a.root / "decisions.json", {"plan": plan, "records": results}
            )
        saved = sealed_read(a.root / "decisions.json")
        if saved["plan"] != plan or jobs.keys() != saved["records"].keys():
            raise ValueError("Unverified roster")
        decisions = {}
        for tag, (text, rows, p, _, _) in jobs.items():
            item = solver.verify(text, rows, prior=p, checkpoint=a.root / "fits" / tag)
            if item["artifact_sha256"] != saved["records"][tag]:
                raise ValueError("Changed trial")
            decisions[tag] = item
        roster = original.requests(a, jobs)
        frozen = original.freeze(
            a, saved["artifact_sha256"], decisions, roster, a.stage == "freeze"
        )
        proof = check_issued(decisions, roster, frozen)
        original._record(
            a.root / "invariance.json",
            {"forecasts": frozen["artifact_sha256"], "zero_commands": proof},
            a.stage == "freeze",
        )
        if a.stage == "freeze":
            return frozen
        return original.score(a, decisions, jobs, roster, frozen)


if __name__ == "__main__":
    parser = train.parser()
    parser.add_argument("--stage", choices=("fit", "freeze", "score"), required=True)
    args = parser.parse_args()
    print(args.stage, run(args)["artifact_sha256"])
