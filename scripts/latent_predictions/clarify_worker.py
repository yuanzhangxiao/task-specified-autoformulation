"""Serve one pair of matched questions per complete explanation on the allocation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("review", "feedback")


def batch(w, plan: dict):
    model, revision = w.MODELS[plan["model"]]
    if plan["revision"] != revision or not 1 <= len(plan["packets"]) <= 32:
        raise ValueError("Wrong weights or roster")
    for i, (key, record) in enumerate(sorted(plan["packets"].items())):
        if w.digest(record) != key or set(record) != set(ARMS):
            raise ValueError("Changed review or missing control")
        for arm in ARMS[:: -1 if i % 2 else 1]:
            yield (
                f"{key}-{arm}",
                {
                    "model": model,
                    "messages": record[arm],
                    "seed": 300 + i,
                    "n": 1,
                    "temperature": 0.7,
                    "max_tokens": w.BUDGET,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "properties",
                            "strict": True,
                            "schema": plan["schema"],
                        },
                    },
                },
            )


if __name__ == "__main__":
    import worker

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("endpoint")
    args = cli.parse_args()
    plan = json.loads((args.root / "plan.json").read_text())
    if plan["adapter"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Changed clarification adapter")
    worker.requests = lambda cfg: batch(worker, cfg)
    worker.run(args.root, args.endpoint)
