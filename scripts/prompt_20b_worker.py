"""Standalone ACES worker for a frozen public interpretation or extension batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from scripts import matched_equation_hybrid_provider as transport
else:
    import generation_transport as transport

FILES = {
    "run_revision_round_20b.sh",
    "revision_round_provider.py",
    "revision_round_io.py",
    "generation_transport.py",
}
PROTOCOL = "public-prompt-20b-1"
MAX_CALLS = 56
MAX_TOKENS = 3584
SEED = 100
SAMPLING = "paired-twelve-seeds-v1"


def request(
    label: str, messages: list[dict], schema: dict, *, sampling: str | None = None
) -> dict:
    """Use a fixed sampling contract for exactly one JSON object per prompt."""
    if not re.fullmatch("[pe][0-9]{2}", label):
        raise ValueError("Expected a public interpretation or extension label")
    if sampling is not None and (sampling != SAMPLING or int(label[1:]) >= 12):
        raise ValueError("Unexpected sampling plan")
    if not (
        isinstance(messages, list)
        and messages
        and all(
            isinstance(m, dict)
            and set(m) == {"role", "content"}
            and m["role"] in {"system", "user"}
            and isinstance(m["content"], str)
            and m["content"].strip()
            for m in messages
        )
        and messages[-1]["role"] == "user"
        and isinstance(schema, dict)
        and schema.get("type") == "object"
    ):
        raise ValueError("Expected public messages and an object schema")
    return {
        "model": transport.MODEL,
        "messages": messages,
        "temperature": 0.8 if sampling else 0.2,
        "max_tokens": MAX_TOKENS,
        "seed": SEED + int(label[1:]) if sampling else SEED,
        "n": 1,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "proposal", "strict": True, "schema": schema},
        },
    }


def load_manifest(root: Path) -> dict:
    """Verify the staged transport, serving revision, request bodies and budget."""
    plan = json.loads((root / "generate.json").read_text())
    calls = plan["requests"]
    if (
        plan["protocol"] != PROTOCOL
        or plan["revision"] != transport.REVISION
        or not 1 <= len(calls) <= MAX_CALLS
        or plan["sha256"] != transport.digest(calls)
        or set(plan["worker_sha256"]) != FILES
    ):
        raise ValueError("Invalid public prompt manifest")
    for name, sha in plan["worker_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Staged file changed: {name}")
    for label, body in calls.items():
        schema = body["response_format"]["json_schema"]["schema"]
        if body != request(
            label, body["messages"], schema, sampling=plan.get("sampling")
        ):
            raise ValueError(f"Sampling contract changed: {label}")
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["generate"])
    cli.add_argument("endpoint")
    args = cli.parse_args()
    transport.run(args.root, args.endpoint, read_manifest=load_manifest)
