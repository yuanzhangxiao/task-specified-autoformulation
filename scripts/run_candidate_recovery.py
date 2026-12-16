"""Continue only unresolved, sealed training fits without touching construction."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_recovery as recovery
from autoformalism.staged_topology import content_hash
from scripts.run_public_cstr_discovery import checkpoint


def _identity(source: Path) -> dict:
    original, labels = recovery.pending(source)
    return {
        "protocol": recovery.PROTOCOL,
        "source_summary": original,
        "labels": labels,
        "src": _source_identity(),
        "runtime": _runtime(),
        "script": content_hash(Path(__file__).read_text()),
        "inputs": {
            label: sealed_read(source / f"{label}.json")["artifact_sha256"]
            for label in labels
        },
    }


def _one(job) -> dict:
    root, source, label, key = job
    print("Checking", label, flush=True)
    e, r, proofs = recovery.load(source, label)
    pin = content_hash([key, label, r["input_sha256"]])

    def save(name, upstream, compute):
        return checkpoint(
            root / "attempts",
            label + "-" + name,
            content_hash([pin, upstream]),
            compute,
        )

    result = checkpoint(root, label, pin, lambda: recovery.run(e, r, proofs, save))
    e.set_resolution(result["steps"])
    verified = e.replay({"parameters": result["fit"]["parameters"]})
    if (
        not verified
        or verified[0] != result["fit"]
        or verified[1]["curves"] != result["curves"]
        or verified[1]["nmse"] != result["nmse"]
    ):
        raise ValueError(f"Selected replay differs for {label}")
    row = {
        k: result[k]
        for k in (
            "selected",
            "nmse",
            "steps",
            "search_calls",
            "numerical_agreement",
            "decision",
        )
    }
    row.update(
        id=label,
        before=result["before"]["nmse"],
        information=result["information"]["status"],
        sensitivity_calls=result["information"]["calls"],
        pairs=[p for p in result["report"]["contrasts"]["pairs"] if p["mandatory"]],
        result=sealed_read(root / f"{label}.json")["artifact_sha256"],
    )
    print("Verified", label, result["decision"]["action"], result["nmse"], flush=True)
    return row


def run(root: Path, source: Path, workers: int) -> dict:
    """Bind the comparison to both the original training inputs and current code."""
    if workers < 1 or root.resolve() == source.resolve():
        raise ValueError("Expected a separate destination and positive worker count")
    with _lock(root):
        identity = _identity(source)
        plan = sealed_write(root / "plan.json", identity)
        jobs = [
            (root, source, label, plan["artifact_sha256"]) for label in plan["labels"]
        ]
        if workers == 1:
            rows = list(map(_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
                rows = list(executor.map(_one, jobs))
        if identity != _identity(source):
            raise ValueError("Changed recovery inputs or source")
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "rows": rows, "training_only": True},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
