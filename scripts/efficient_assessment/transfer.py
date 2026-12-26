"""Check the existing rival grammar against externally prepared public packets.

This research probe does not supply forecasts, alternatives or model scores
to the frozen forecast experiment. It checks a different capability.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from graphlib import CycleError
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.research.formal_task import Task
from scripts.competing_hypotheses import grammar, numerics, public, selection
from scripts.formal_evaluation import identity
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export, read
from scripts.pathway_assessment.specification import compile_task

from . import protocol


def packet(folder: Path, name: str, files: dict[str, str]) -> tuple[Task, list[dict]]:
    """Use only the sealed training packet. Replace all opaque IDs by positions."""
    expected = {"proposer_prompt.txt", "task.json", "observation.json", "train.json"}
    if (
        not name
        or Path(name).name != name
        or name in {".", ".."}
        or set(files) != expected
    ):
        raise ValueError("Invalid public packet")
    source = folder / name
    if (
        source.is_symlink()
        or {p.name for p in source.iterdir()} != expected
        or any(
            (source / file).is_symlink() or identity.sha(source / file) != files[file]
            for file in expected
        )
    ):
        raise ValueError("Unexpected or altered training files")
    task = Task.model_validate(read_seal(source / "task.json"))
    x = read_seal(source / "train.json")
    obs = read_seal(source / "observation.json")
    if x["name"] != "train" or content_sha256(x["rows"]) != x["fingerprint"]:
        raise ValueError("Changed training split")
    if obs["percent"] != 0 or obs["post_start_errors"] != "none":
        raise ValueError("Only the clean training design was registered")
    return task, adapt(x["rows"])


def adapt(rows: list[dict]) -> list[dict]:
    names = [r["trajectory_id"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate trajectory")
    return [
        {
            "trajectory_id": f"train_{i:04}",
            "time": r["time"],
            "targets": r["targets"],
            "inputs": r["external_inputs"],
            "auxiliaries": r["auxiliaries"],
            "covariates": r["fixed_covariates"],
        }
        for i, r in enumerate(rows)
    ]


def freeze(task: Task, rows: list[dict], fold: int) -> dict:
    """Commit the two-sided choices and forecasts before any held outcomes."""
    requirements = [q.key for q in compile_task(task)]
    try:
        pr = grammar.compile_program(task)
    except CycleError:
        return {"status": "unsupported_cyclic_paths", "keys": requirements}
    info = selection.select(pr, numerics.split(task, rows, fold))
    return {
        "status": "selected",
        "keys": requirements,
        "graphs": len(pr.bank),
        "fit": info,
    }


def describe(results: list[dict], rows: list[dict]) -> dict:
    """Only aggregate if both halves are available."""
    first = results[0]
    if len(results) != 2 or any(
        (r["status"], r["keys"]) != (first["status"], first["keys"]) for r in results
    ):
        raise ValueError("Incomplete assessment")
    report = {"status": first["status"], "keys": first["keys"], "probability": None}
    if report["status"] != "selected":
        return report
    folds = [public.score(r["fit"], rows) for r in results]
    report.update(
        graphs=first["graphs"],
        trials=sum(x["trials"] for x in folds),
        folds=folds,
        contrasts={
            arm: {
                claim: public.contrast(folds, arm, claim, "rival")
                for claim in x["against"]
            }
            for arm, x in folds[0]["arms"].items()
        },
    )
    return report


def run(intake: Path, digest: str, root: Path) -> dict:
    manifest = read(intake / "intake.json", digest)
    config = {"name": "formal_rivals_intake_1", "public_sha256": digest}
    with _lock(root):
        seal = locks.pin(root, config, protocol.identity(("transfer",)))
        saved = {}
        for i, (key, item) in enumerate(sorted(manifest["packets"].items())):
            task, rows = packet(intake / "intake", key, item["files"])
            answers = [
                locks.stage(
                    root, f"pair_{i:03}_{j}", seal, partial(freeze, task, rows, j)
                )
                for j in range(2)
            ]
            saved[key] = (answers, rows)
        records = {k: describe(*args) for k, args in saved.items()}
        result = export(
            root / "results.json", {"plan": seal, "config": config, "tasks": records}
        )
        return {
            "digest": result,
            "plan": seal,
            "tasks": len(records),
            "admitted": sum(r["status"] == "selected" for r in records.values()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("intake", type=Path)
    p.add_argument("digest")
    p.add_argument("root", type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
