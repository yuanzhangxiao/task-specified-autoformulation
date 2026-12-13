"""Independent audit and validation of sealed common-constructor choices."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import discovery_checks as checks
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts import run_common_construction as run
from scripts import score_automatic_construction as historical
from scripts import score_input_revision as independent


def _review(contract, reviewed, spec, fit, train):
    """Compare inferred and reviewed obligations after the choice is immutable."""
    if contract["mode"] != reviewed["mode"]:
        return {"reasons": ["different interpreted roles"]}
    if contract["mode"] == "system":
        return independent.assess_profile(spec, fit, train, contract, reviewed)
    return checks.training_checks(reviewed, spec, fit, train)


def _package(root, plan, records, decision):
    models = {}
    for key, result in records.items():
        job = plan["jobs"][key]
        candidate = run.selected(job, result)
        if not candidate:
            continue
        item = plan["settings"]["inputs"][job["task"]]
        spec = candidate["spec"]
        models[key] = {
            "task": job["task"],
            "choice": result["choice"],
            "training": item["training"],
            "prompt": item["prompt"],
            "graph": spec["graph"],
            "family": spec["family"],
            "formula": spec["formula"] | {"parameters": candidate["fit"]["parameters"]},
            "evidence": spec["evidence"],
            "edit": spec.get("revision"),
            "training_nmse": candidate["audit"]["nmse"],
        }
    return sealed_write(
        root / "training_models.json",
        {
            "protocol": "common-training-starts-1",
            "ordered": decision["ordered"],
            "frozen": decision["artifact_sha256"],
            "models": models,
        },
    )


def _score(key, job, result, candidate, contract, reviewed, train, val):
    task = job["task"]
    spec, fit = candidate["spec"], candidate["fit"]
    review = _review(contract, reviewed, spec, fit, train)
    forecast = gates.replay(spec, fit, val, "val", contract)
    features = forecast["features"]
    if forecast["curves"] and task == "t2-easy":
        features.update(historical._meals(val, forecast["curves"], fit["scales"], spec))
    reasons = review["reasons"] + forecast["reasons"]
    return {
        "id": key,
        "status": "audited",
        "task": task,
        "index": job["index"],
        "choice": result["choice"],
        "spec": spec,
        "family": spec["family"],
        "parameters": fit["parameters"],
        "reasons": reasons,
        "eligible": not reasons,
        "training_nmse": candidate["audit"]["nmse"],
        "validation_nmse": forecast["nmse"],
        "reference_nmse": historical.REFERENCES[task],
        "curves": forecast["curves"],
        "features": {
            "review": review,
            "validation": features,
            "training": candidate["audit"],
        },
        "strict_pointwise_excluded": job["preflight"].get(
            "strict_pointwise_excluded", False
        ),
    }


def score(root: Path) -> dict:
    """Keep independent checks and reference scores out of training."""
    with _lock(root):
        plan, records, decision, train = run.verified(root)
        starts = _package(root, plan, records, decision)
        inputs, models = {}, {}
        for task, release in base.TASKS.items():
            packet = base.PUBLIC / release
            parsed = plan["settings"]["inputs"][task]["contract"]
            reviewed = base._contract(
                packet, (packet / "proposer_prompt.txt").read_text()
            )
            val = base.events(packet, "val")
            inputs[task] = {
                "profile": content_hash(reviewed),
                "validation": content_hash(val),
                "parsed_paths": parsed.get("required_paths", []),
                "reviewed_paths": reviewed.get("required_paths", []),
            }
            for key, job in plan["jobs"].items():
                if job["task"] != task:
                    continue
                pick = run.selected(job, records[key])
                if pick:
                    models[key] = _score(
                        key, job, records[key], pick, parsed, reviewed, train[task], val
                    )
        return sealed_write(
            root / "scores.json",
            {
                "protocol": "common-construction-audit-1",
                "test_data_opened": False,
                "source": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(historical.__file__),
                        Path(independent.__file__),
                    )
                },
                "frozen": decision["artifact_sha256"],
                "leaders": decision["leaders"],
                "training_models": starts["artifact_sha256"],
                "evaluation": inputs,
                "models": models,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=run.ROOT)
    batch = score(p.parse_args().root)
    for limit, group in batch["leaders"].items():
        for task, key in group.items():
            model = batch["models"].get(key, {})
            print(limit, task, key, model.get("validation_nmse"), model.get("reasons"))
