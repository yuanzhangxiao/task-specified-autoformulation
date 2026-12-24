"""Stand-alone adapter for precommitted, constrained requests on one GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def batch(w, plan: dict):
    """Yield just the registered chat payload, with one receipt per request."""
    model, revision = w.MODELS[plan["model"]]
    if plan["revision"] != revision or not 1 <= len(plan["rows"]) <= 192:
        raise ValueError("Unregistered weights or batch size")
    seen = set()
    for label, request in plan["rows"]:
        if (
            w.digest(request) != label
            or label in seen
            or request["model"] != model
            or request["n"] != 1
            or not 1 <= request["max_tokens"] <= w.BUDGET
            or request["response_format"]["type"] != "json_schema"
            or not request["response_format"]["json_schema"]["strict"]
        ):
            raise ValueError("Invalid or duplicate public request")
        seen.add(label)
        yield label, request


if __name__ == "__main__":
    import worker

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("endpoint")
    a = cli.parse_args()
    book = json.loads((a.folder / "plan.json").read_text())
    if book["adapter"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Adapter changed")
    worker.requests = lambda plan: batch(worker, plan)
    worker.run(a.folder, a.endpoint)
