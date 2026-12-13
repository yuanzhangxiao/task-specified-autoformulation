"""Rebuild all public constructions using staged deterministic interpretation."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import role_constraints
from autoformalism.staged_topology import content_hash
from scripts import run_common_construction as run

ROOT = Path("output/role-constraints-20261213")


def inputs() -> tuple[dict, dict]:
    """Retain earlier deterministic successes and apply one fallback to the rest."""
    settings, rows = run.inputs(suite=True)
    settings["protocol"] = "public-role-constraints-1"
    settings["launchers"][Path(__file__).name] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    for task, failure in list(settings["abstentions"].items()):
        packet = run.base.PUBLIC / settings["releases"][task]
        prompt = (packet / "proposer_prompt.txt").read_text()
        train = run.base.events(packet, "train")
        if (
            content_hash(prompt) != failure["prompt"]
            or content_hash(train) != failure["training"]
        ):
            raise ValueError("Changed public inputs")
        try:
            answer, contract = role_constraints.interpret(prompt, train)
        except ValueError as exc:
            failure["detail"] = str(exc)
            continue
        settings["inputs"][task] = {
            "prompt": failure["prompt"],
            "training": failure["training"],
            "contract": contract,
            "interpretation": answer,
        }
        rows[task] = train
        del settings["abstentions"][task]
    return settings, rows


def verified(root: Path) -> tuple:
    """Check every sealed training choice before reading any evaluation data."""
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "frozen.json")
    settings, rows = inputs()
    if settings != plan["settings"]:
        raise ValueError("Public release or policy changed")
    results, decision = run._decision(root, plan)
    if lock != decision | {"artifact_sha256": content_hash(decision)}:
        raise ValueError("Training decision differs")
    return plan, results, lock, rows


def freeze(root: Path, workers: int) -> dict:
    """Use the existing candidate, fit, revision and training selection rules."""
    if workers not in range(1, 13):
        raise ValueError("Expected 1-12 workers")
    with run._lock(root):
        if (root / "frozen.json").exists():
            return verified(root)[2]
        settings, rows = inputs()
        plan = run._plan(root, settings, rows)
        args = [
            (
                root,
                key,
                job,
                content_hash([plan["artifact_sha256"], key]),
                settings["inputs"][job["task"]]["contract"],
                rows[job["task"]],
                settings["fit"],
                settings["intermediate"],
            )
            for key, job in plan["jobs"].items()
            if not (root / "fits" / f"{key}.json").exists()
        ]
        if args:
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(run._worker, args))
        _, decision = run._decision(root, plan)
        return sealed_write(root / "frozen.json", decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "verify"])
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if args.action == "verify":
        result = verified(args.root)[2]
    else:
        result = freeze(args.root, args.workers)
    print(result["artifact_sha256"], result["leaders"]["24"])
