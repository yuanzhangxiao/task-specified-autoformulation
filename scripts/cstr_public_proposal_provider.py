"""Five independent GPT-OSS-20B generations on a pinned ACES server."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from scripts import matched_equation_hybrid_provider as transport
else:
    import generation_transport as transport

SEEDS = tuple(range(100, 105))
PROTOCOL = "public-cstr-from-scratch-20b-1"
MAX_TOKENS = 3584
ROSTER = {f"seed-{s}" for s in SEEDS}
FILES = {
    "run_revision_round_20b.sh",
    "revision_round_provider.py",
    "revision_round_io.py",
    "generation_transport.py",
}


def load_manifest(root: Path) -> dict:
    """Refuse mixed prompts, other seeds, wrong budgets, or changed serving code."""
    manifest = json.loads((root / "generate.json").read_text())
    calls = manifest["requests"]
    if (
        manifest["protocol"] != PROTOCOL
        or manifest["revision"] != transport.REVISION
        or manifest["sha256"] != transport.digest(calls)
        or set(calls) != ROSTER
        or set(manifest["worker_sha256"]) != FILES
    ):
        raise ValueError("Incorrect five-seed experiment manifest")
    reference = {k: v for k, v in calls["seed-100"].items() if k != "seed"}
    for label, req in calls.items():
        if (
            req["seed"] != int(label[5:])
            or req["model"] != transport.MODEL
            or req["n"] != 1
            or req["max_tokens"] != MAX_TOKENS
            or reference != {k: v for k, v in req.items() if k != "seed"}
            or not req["response_format"]["json_schema"]["strict"]
        ):
            raise ValueError(
                "Expected five copies of the same prompt with distinct seeds"
            )
    for name, digest in manifest["worker_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Staged serving file differs: {name}")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["generate"])
    cli.add_argument("endpoint")
    args = cli.parse_args()
    transport.run(args.root, args.endpoint, read_manifest=load_manifest)
