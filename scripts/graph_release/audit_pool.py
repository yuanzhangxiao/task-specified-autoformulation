"""Public training audit. The constructor never receives a packet identifier."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import (
    integrated_specification,
    joint_construction,
    prose_reader,
)
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as public

from . import locks, pool


def review(prompt: str, train: list[dict]) -> dict:
    read = prose_reader.incumbent(prompt, train)
    if read is None:
        return {"status": "unresolved language"}
    reader, contract = read
    report = integrated_specification.assess(contract, train)
    if report["status"] == "conflict":
        return {"status": "specification conflict", "report": report}
    if report["reasons"] and "unsupported_preparation" in report["reasons"]:
        return {"status": "unresolved preparation", "report": report}
    plan = joint_construction.requests(contract, train, report)
    batch = pool.generate(plan, train, 2)
    graph = batch["graph_screen"]
    eligible = [r for r in graph["pool"] if r["structurally_eligible"]]
    return {
        "status": "proposed" if batch["candidates"] else "no eligible parent",
        "reader": reader,
        "obligations": len(graph["public"]),
        "witnesses": len(graph["witnesses"]),
        "cuts": len(graph["cuts"]),
        "proposed": len(graph["pool"]),
        "qualified": len(eligible),
        "original": graph["seed_ids"],
        "issued": [m["spec_sha256"] for m in batch["provenance"]],
        "repaired": sum(m["origin"] == "graph_completion" for m in batch["provenance"]),
        "receipt": graph,
    }


def run(root: Path, directory: Path) -> list:
    inputs = [
        (p.name, (p / "proposer_prompt.txt").read_text(), public.events(p, "train"))
        for p in sorted(directory.iterdir())
        if (p / "proposer_prompt.txt").is_file()
    ]
    if not inputs:
        raise ValueError("No public packets")
    with _lock(root):
        pin = locks.pin(
            root,
            {"inputs": content_hash(inputs)},
            {
                "pool": pool.constructor_id(),
                "audit": locks.revision("audit_pool"),
                "reader": content_hash(Path(public.__file__).read_text()),
            },
        )
        results = []
        for i, (name, prompt, train) in enumerate(inputs):
            out = locks.stage(
                root, f"packet_{i:02}", pin, lambda p=prompt, r=train: review(p, r)
            )
            print(
                i,
                name,
                out["status"],
                out.get("proposed"),
                out.get("qualified"),
                out.get("original") != out.get("issued"),
                flush=True,
            )
            results.append(
                {"packet": name, **{k: v for k, v in out.items() if k != "receipt"}}
            )
        return sealed_write(root / "summary.json", {"plan": pin, "results": results})[
            "results"
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--directory", type=Path, default=public.PUBLIC)
    args = parser.parse_args()
    run(args.root, args.directory)
