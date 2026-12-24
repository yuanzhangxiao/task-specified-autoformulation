"""Stand-alone paired order adapter for the existing journaled GPU worker."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def batch(w, plan: dict):
    """Pair each query with a reversal, keeping the seed and schema fixed."""
    model, revision = w.MODELS[plan["model"]]
    questions = plan["packets"]
    if plan["revision"] != revision or not 1 <= len(questions) <= 8:
        raise ValueError("Unknown weights or unexpected number of packets")
    for seed in (100, 101):
        for key, messages in sorted(questions.items()):
            if w.digest(messages) != key or len(messages["orders"]) != 2:
                raise ValueError("Modified packet or missing reversal")
            for side in (0, 1) if seed % 2 == 0 else (1, 0):
                yield (
                    f"{key}-{seed}-{side}",
                    {
                        "model": model,
                        "messages": messages["orders"][side],
                        "seed": seed,
                        "n": 1,
                        "temperature": 0.7,
                        "max_tokens": w.BUDGET,
                        "reasoning_effort": "low",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "predictions",
                                "strict": True,
                                "schema": messages["schema"],
                            },
                        },
                    },
                )


def attach(w):
    """Install only on a private copy of the worker or its dedicated process."""
    w.requests = lambda cfg: batch(w, cfg)


if __name__ == "__main__":
    import worker

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("endpoint")
    args = cli.parse_args()
    plan = json.loads((args.root / "plan.json").read_text())
    if plan["adapter"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Changed GPU adapter")
    attach(worker)
    worker.run(args.root, args.endpoint)
