"""Check the unchanged first route of the hybrid interpreter on original texts.

Rebuild contracts using only public prompts and training packets. After sealing
them, verify archived training decisions and replay their fixed coefficients.
This is a regression test of the inputs and outcomes, not a refitting claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import prose_reader
from autoformalism.staged_topology import content_hash
from scripts import run_role_constraints as trial
from scripts import score_role_constraints as evaluation
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/hybrid-reference-20261213-v2")
# Pin the development comparison, including its links to the training lock.
REFERENCE = "6a2c9a8e4aa73cfac0bb344051329e872e97761e0e7e95079892e5ea72338ca8"


def _scorers() -> dict:
    """Identify the scoring scripts independently of any archive paths."""
    old = evaluation.prior
    paths = [Path(m.__file__) for m in (evaluation, old, old.review, old.prior)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _routes(settings: dict) -> dict:
    """Check the live rule dispatcher, including original abstentions."""
    routes = {}
    for name, release in settings["releases"].items():
        packet = trial.run.base.PUBLIC / release
        choice = prose_reader.incumbent(
            (packet / "proposer_prompt.txt").read_text(),
            trial.run.base.events(packet, "train"),
        )
        if (choice[1] if choice else None) != settings["inputs"].get(name, {}).get(
            "contract"
        ):
            raise ValueError("Hybrid dispatcher changed a contract")
        routes[name] = choice[0] if choice else "abstain"
    return routes


def _contracts(root: Path) -> tuple[dict, dict, dict]:
    """Seal fresh inputs before reading the training plan or review labels."""
    settings, training = trial.inputs()
    inputs = settings["inputs"]
    abstentions = settings["abstentions"]
    if (
        inputs.keys() != training.keys()
        or inputs.keys() & abstentions.keys()
        or inputs.keys() | abstentions.keys() != settings["releases"].keys()
    ):
        raise ValueError("Unaccounted original task")
    record = sealed_write(
        root / "contracts.json",
        {
            "protocol": "hybrid-original-regression-1",
            "routes": _routes(settings),
            "checker": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "settings": content_hash(settings),
            "contracts": {k: content_hash(v["contract"]) for k, v in inputs.items()},
            "abstentions": content_hash(abstentions),
            "source": settings["source"],
            "runtime": settings["runtime"],
        },
    )
    return settings, training, record


def _decisions(root: Path, settings: dict, record: dict) -> tuple[dict, dict]:
    """Reassemble training decisions from fit receipts with the frozen policy."""
    plan = sealed_read(trial.ROOT / "plan.json")
    archived = plan["settings"]
    # A fresh implementation can reproduce forecasts. Never substitute its
    # identity into the old plan or allow an altered budget or runtime.
    if settings != archived | {"source": settings["source"]}:
        raise ValueError("Original contracts, training inputs or runtime changed")
    fits, decision = trial.run._decision(trial.ROOT, plan)
    prior = sealed_read(trial.ROOT / "frozen.json")
    if prior != decision | {"artifact_sha256": content_hash(decision)}:
        raise ValueError("Saved training decisions differ")
    leaders = decision["leaders"][str(max(settings["limits"]))]
    if leaders.keys() != settings["inputs"].keys():
        raise ValueError("Incomplete training selection")
    models = {}
    for task, key in leaders.items():
        if key is not None:
            job = plan["jobs"][key]
            model = trial.run.selected(job, fits[key])
            if job["task"] != task or not model or model["audit"]["reasons"]:
                raise ValueError("Invalid training leader")
            models[task] = model
    locked = sealed_write(
        root / "selection.json",
        {
            "contracts": record["artifact_sha256"],
            "training_plan": plan["artifact_sha256"],
            "training_lock": prior["artifact_sha256"],
            "prior_source": archived["source"],
            "current_source": settings["source"],
            "source_matches": settings["source"] == archived["source"],
            "runtime_matches": True,
            "receipts": len(fits),
            "leaders": leaders,
        },
    )
    return locked, models


def _outcome(result: dict) -> dict:
    """Require the independent mechanism audit and the numerical replay."""
    if (
        result.get("profile", {}).get("status") != "verified"
        or result["reasons"]
        or result["training_reasons"]
        or not result["curves"]
        or result["nmse"] is None
        or not math.isfinite(result["nmse"])
    ):
        raise ValueError("Unverified reference outcome")
    return {
        "nmse": result["nmse"],
        "curves": content_hash(result["curves"]),
        "profile": content_hash(result["profile"]),
        "result": content_hash(result),
    }


def _replay(packet: Path, contract: dict, model: dict, train: list, val: list) -> dict:
    return _outcome(evaluation.prior._score(packet, contract, model, train, val))


def run(root: Path = ROOT) -> dict:
    """Fail on losses, additions, degraded mechanisms or any changed forecast."""
    if root.resolve().is_relative_to(trial.ROOT.resolve()):
        raise ValueError("Keep the reference archive read-only")
    with _lock(root):
        settings, training, contracts = _contracts(root)
        locked, models = _decisions(root, settings, contracts)
        prior = sealed_read(trial.ROOT / "scores.json")
        if (
            prior["artifact_sha256"] != REFERENCE
            or prior["training"] != locked["training_lock"]
            or prior["scoring"] != _scorers()
            or prior["tasks"].keys() != settings["releases"].keys()
            or models.keys() != {k for k, v in prior["tasks"].items() if v["verified"]}
            or not models
        ):
            raise ValueError("Scoring reference, code or selected set differs")
        outcomes = {}
        for task, model in models.items():
            old = prior["tasks"][task]
            contract = settings["inputs"][task]["contract"]
            packet = trial.run.base.PUBLIC / settings["releases"][task]
            val = trial.run.base.events(packet, "val")
            if (
                locked["leaders"][task] != old["leader"]
                or old["contract"] != contract
                or old["validation"] != content_hash(val)
            ):
                raise ValueError(f"Changed comparison inputs for {task}")
            digest = checkpoint(
                root / "forecasts",
                content_hash(task),
                content_hash([locked["artifact_sha256"], task, REFERENCE]),
                partial(_replay, packet, contract, model, training[task], val),
            )
            if digest != _outcome(old["result"]):
                raise ValueError(f"Changed audit or forecast for {task}")
            outcomes[task] = digest
        return sealed_write(
            root / "summary.json",
            {
                "protocol": contracts["protocol"],
                "contract_record": contracts["artifact_sha256"],
                "selection": locked["artifact_sha256"],
                "reference_scores": REFERENCE,
                "reference_plan": locked["training_plan"],
                "reference_training": locked["training_lock"],
                "source_matches": locked["source_matches"],
                "runtime_matches": locked["runtime_matches"],
                "contracts": len(settings["inputs"]),
                "abstentions": len(settings["abstentions"]),
                "receipts": locked["receipts"],
                "verified": len(outcomes),
                "forecasts": outcomes,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    summary = run(cli.parse_args().root)
    print(json.dumps({k: v for k, v in summary.items() if k != "forecasts"}, indent=2))
