"""Supplementary deterministic construction with a single nonnegative stock."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts import run_lifespan_revision as run


def candidates() -> dict:
    """Cross one source plus feedback with positive powers and two saturations."""
    choices = {}
    flows = {"constant": "a", "loss": "a - b * x", "growth": "a + b * x"}
    responses = {
        "power": "{v}",
        "rational": "({v}) / (1 + ({v}))",
        "exp": "1 - exp(-({v}))",
    }
    for name, rhs in flows.items():
        for degree in [1, 2, 4, 8]:
            for kind, template in responses.items():
                # Start from zero. A constant source with a pure power has
                # redundant rate and scale. Fix its rate in this case.
                derivative = "1" if name == "constant" and kind == "power" else rhs
                choices[f"{name}-{kind}-{degree}"] = {
                    "states": [{"name": "x", "initial": "0", "rhs": derivative}],
                    "output": template.format(v=f"x ** {degree}"),
                }
    return choices


def experiment(table: Path, folder: Path, tail: int) -> dict:
    """Choose the best parent in each feedback class on development data alone."""
    w = run.ref.Window(0, tail)
    if tail not in (1, 2, 3):
        raise ValueError("Missing open interval")
    data = run.ref.read_table(table)
    options = candidates()
    policy = run._identity(data, options) | {
        "grammar": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tail": tail,
    }
    run.trial._save_once(folder / "policy.json", policy)
    key = content_hash(policy)
    roster = {}
    for label, reply in options.items():
        roster[label] = run.trial._checkpoint(
            folder / "parents" / f"{label}.json",
            content_hash([key, label]),
            lambda reply=reply: run._initial(reply, data, w, False),
        )
    parents = {}
    for group in sorted({k.split("-")[0] for k in roster}):
        valid = [
            k
            for k, r in roster.items()
            if k.startswith(group + "-") and r["status"] == "fit"
        ]
        parents[group] = min(
            valid, key=lambda k: (roster[k]["baseline"]["deviance"], k), default=None
        )
    run.trial._save_once(
        folder / "parents.json", {"selected": parents, "roster": roster}
    )
    return run.finalize(parents, roster, folder, data, w, key, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tail", choices=(1, 2, 3), type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(experiment(args.table, args.folder, args.tail), indent=2))
