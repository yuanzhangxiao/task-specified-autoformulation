"""One blinded submission of the scientific reporting policy and unmodified fields."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import blind, disclosure, locks, release, statement_transfer


def implementation() -> dict:
    return {
        "driver": locks.revision("report_transfer"),
        "registered": statement_transfer.identity(),
        "layer": disclosure.implementation(),
    }


def augment(item: dict, record: dict) -> dict:
    """No decisions or labels from other systems are arguments."""
    if item["export"] != record["export"] or item["status"] != record["assessment"]:
        raise ValueError("Different export or evidence")
    if item["status"] != "assessed":
        d = {
            "report_probability": None,
            "report_lower": 0.0,
            "report_upper": 1.0,
            "status": "unresolved",
        }
    else:
        if item["action"] != record["review"] or item["rule"] != record["rule"]:
            raise ValueError("Change to original rule")
        d = record["statements"][item["claim"]]
    return item | {
        "guarded_probability": d["report_probability"],
        "guarded_lower": d["report_lower"],
        "guarded_upper": d["report_upper"],
        "guard_status": d["status"],
    }


def run(root: Path, path: Path, digest: str, workers: int = 1) -> dict:
    with _lock(root):
        code = implementation()
        plan = locks.pin(root, {"protocol": digest}, code)
        cases = statement_transfer.registry(path, digest)
        raw = root / "raw"
        receipt = statement_transfer.run(raw, path, digest, workers)
        if receipt["sha256"] != blind.digest(raw / "statements.json"):
            raise ValueError("Submission differs")
        rows = sealed_read(raw / "locked.json")["decisions"]
        output = {}
        for k, info in sorted(cases.items()):
            r = disclosure.run(
                root / "reports" / k, raw / k, blind._packet(path, k, info)
            )
            output[k] = augment(rows[k], r)
        if (
            cases != statement_transfer.registry(path, digest)
            or code != implementation()
        ):
            raise ValueError("Changed study")
        p = root / "statements.json"
        if p.exists():
            if release.read_json(p) != output:
                raise ValueError("Changed report")
        else:
            atomic_json(p, output)
        return sealed_write(
            root / "receipt.json",
            {
                "plan": plan,
                "raw": receipt["artifact_sha256"],
                "implementation": content_hash(code),
                "systems": len(output),
                "sha256": blind.digest(p),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--identity", action="store_true")
    for k in ("root", "challenge"):
        cli.add_argument("--" + k, type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if args.identity:
        print(content_hash(implementation()))
    elif not (args.root and args.challenge and args.sha256):
        cli.error("Need --root, --challenge and --sha256")
    else:
        print(run(args.root, args.challenge, args.sha256, args.workers))
