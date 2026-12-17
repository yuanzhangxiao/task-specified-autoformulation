"""Replay one position in a training-only construction search across fit seeds.

Rebuild the shortlist from the public task. The archived fit is a replication
check, never an initializer. The first start stays fixed in each two-start fit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_common_construction as study


def _code() -> dict:
    paths = (
        Path(__file__),
        *(Path(m.__file__) for m in (study, study.base, study.cache)),
    )
    return {
        "src": _source_identity(),
        "launchers": {p.name: content_hash(p.read_text()) for p in paths},
        "runtime": _runtime(),
    }


def _panel(
    source: Path, task: str, index: int, count: int
) -> tuple[dict, dict, list, dict]:
    """Verify the historical training receipts and reparse just this task."""
    archive = sealed_read(source / "plan.json")
    settings = archive["settings"]
    key = f"{task}-{index:02d}"
    if (
        settings["protocol"] != "common-construction-1"
        or settings["fit"]["starts"] != 2
        or task not in study.base.TASKS
        or key not in archive["jobs"]
        or index < 1
        or count < 1
    ):
        raise ValueError(
            "Expected a registered training parent and a positive seed count"
        )
    receipt = sealed_read(source / "fits" / f"{key}.json")
    frozen = sealed_read(source / "frozen.json")
    if (
        receipt["upstream"] != content_hash([archive["artifact_sha256"], key])
        or frozen["plan"] != archive["artifact_sha256"]
        or frozen["receipts"][key] != receipt["artifact_sha256"]
    ):
        raise ValueError("Control fit differs from frozen training decisions")
    packet = study.base.PUBLIC / study.base.TASKS[task]
    rows = study.base.events(packet, "train")
    prompt = (packet / "proposer_prompt.txt").read_text()
    contract = study.common_prompt.interpret(prompt, rows)
    inputs = {
        "training": content_hash(rows),
        "prompt": content_hash(prompt),
        "contract": contract,
    }
    if inputs != settings["inputs"][task]:
        raise ValueError("Training inputs or interpretation changed")
    budget = settings["fit"]
    control = budget["seed"]
    plan = {
        "protocol": "response-starts-1",
        "training_only": True,
        "archive": archive["artifact_sha256"],
        "control": receipt["artifact_sha256"],
        "task": task,
        "inputs": inputs,
        "width": max(settings["limits"]),
        "index": index,
        "spec": content_hash(archive["jobs"][key]["spec"]),
        "budget": budget,
        "seeds": list(range(control, control + count)),
        "code": _code(),
    }
    return plan, contract, rows, receipt["result"]


def _describe(seed: int, result: dict) -> dict:
    """Include rejected fits in the denominator. Never select across seeds."""
    finding = result.get("finding", {})
    target = finding.get("target")
    choice = result["choice"]
    audit = result.get("audit", result["initial"])
    if choice and choice != "parent":
        audit = result["attempts"][choice]["audit"]
    return {
        "seed": seed,
        "choice": choice,
        "training_nmse": audit.get("nmse") if choice else None,
        "driver": finding.get("driver"),
        "target": target,
        "pairs": audit.get("targets", {}).get(target, {}).get("pairs", []),
        "reasons": audit["reasons"],
        "receipt": content_hash(result),
    }


def run(root: Path, source: Path, task: str, index: int, count: int) -> dict:
    """Reproduce the original fit first, then vary only the parent fit seed."""
    if root.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose an independent output directory")
    with _lock(root):
        config, contract, train, original = _panel(source, task, index, count)
        plan = sealed_write(root / "plan.json", config)
        pin = plan["artifact_sha256"]
        inventory = study.cache.checkpoint(
            root,
            "inventory",
            pin,
            partial(study.search.generate, contract, train, plan["width"]),
        )
        spec = inventory["shortlist"][index - 1]["spec"]
        if content_hash(spec) != plan["spec"]:
            raise ValueError("Regenerated parent differs from archived parent")
        outputs = []
        for seed in plan["seeds"]:
            budget = plan["budget"] | {"seed": seed}
            result = study.cache.checkpoint(
                root / "fits",
                str(seed),
                content_hash([pin, budget]),
                partial(study._compute, spec, contract, train, budget),
            )
            if seed == plan["budget"]["seed"] and result != original:
                raise ValueError("Control fit did not reproduce the archived result")
            outputs.append(_describe(seed, result))
        if _code() != plan["code"]:
            raise ValueError("Implementation changed during fitting")
        choices = Counter(r["choice"] or "rejected" for r in outputs)
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "control_reproduced": True,
                "choices": dict(choices),
                "rows": outputs,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--source", default=study.ROOT, type=Path)
    cli.add_argument("--task", required=True)
    cli.add_argument(
        "--index", required=True, type=int, help="One-based parent position"
    )
    cli.add_argument(
        "--count", type=int, default=10, help="Seeds including archived control"
    )
    args = cli.parse_args()
    result = run(args.root, args.source, args.task, args.index, args.count)
    print(result["choices"], result["artifact_sha256"])
