"""Secondary Qwen run. Same paired questions and budgets, direct answers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def batch(w, paired, plan: dict):
    """Visit all original single-contrast batches exactly once."""
    if plan["model"] != "qwen" or plan["mode"] != "direct":
        raise ValueError("Unsupported decoding condition")
    keys = [k for group in plan["groups"] for k in group]
    if sorted(keys) != sorted(plan["packets"]) or not 1 <= len(keys) <= 24:
        raise ValueError("Wrong direct answer roster")
    for group in plan["groups"]:
        subset = {k: plan["packets"][k] for k in group}
        for name, body in paired.batch(w, {**plan, "packets": subset}):
            del body["reasoning_effort"]
            body["chat_template_kwargs"] = {"enable_thinking": False}
            yield name, body


def attach(w, paired):
    """Install in a dedicated worker process."""
    w.requests = lambda plan: batch(w, paired, plan)


if __name__ == "__main__":
    import pair_worker
    import worker

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("endpoint")
    args = cli.parse_args()
    plan = json.loads((args.root / "plan.json").read_text())
    for key, path in (("direct", __file__), ("adapter", pair_worker.__file__)):
        if plan[key] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError("Changed GPU adapter")
    attach(worker, pair_worker)
    worker.run(args.root, args.endpoint)
