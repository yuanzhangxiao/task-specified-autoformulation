"""Stand-alone worker for scientific questions with no proposed equations supplied."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def batch(w, plan: dict):
    """The same messages under two decoding modes. Do the shorter batch first."""
    model, revision = w.MODELS["qwen"]
    if (
        plan["model"] != "qwen"
        or plan["revision"] != revision
        or not 1 <= len(plan["packets"]) <= 8
    ):
        raise ValueError("Incorrect checkpoint or request budget")
    for mode in ("direct", "primary"):
        options = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if mode == "direct"
            else {"reasoning_effort": "low"}
        )
        for seed in (100, 101):
            for key, rec in sorted(plan["packets"].items()):
                if w.digest(rec) != key:
                    raise ValueError("Wrong prompt")
                yield (
                    f"{key}-{seed}-{mode}",
                    {
                        "model": model,
                        "messages": rec["messages"],
                        "n": 1,
                        "seed": seed,
                        "temperature": 0.7,
                        "max_tokens": w.BUDGET,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "latent_hypotheses",
                                "strict": True,
                                "schema": rec["schema"],
                            },
                        },
                        **options,
                    },
                )


if __name__ == "__main__":
    import worker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("endpoint")
    args = parser.parse_args()
    manifest = json.loads((args.root / "plan.json").read_text())
    if manifest["adapter"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Changed driver")
    worker.requests = lambda cfg: batch(worker, cfg)
    worker.run(args.root, args.endpoint)
