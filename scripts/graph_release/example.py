"""Create a small reproducible public problem, a conflicting prompt and a new input.

Run with --root pointing to a new output directory. No equation or future
target is passed to construction. This is a wiring check, not an evaluation.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash


def _event(index: int) -> dict:
    """A varying pulse. The new pulse differs from every training pulse."""
    t = [j / 16 for j in range(17)]
    driver = [max(0, 8 - abs(j - index - 4)) / 8 for j in range(17)]
    return {
        "time": t,
        "inputs": {"drive": driver},
        "auxiliaries": {},
        "covariates": {},
        "initial": {"level": 2.0},
    }


def _train(i: int) -> dict:
    event = _event(i)
    y = [event.pop("initial")["level"]]
    u = event["inputs"]["drive"]
    for a, b in pairwise(u):
        y.append(y[-1] + (a + b) / 64)
    return event | {"trajectory_id": f"train_{i:03}", "targets": {"level": y}}


def make(root: Path) -> dict:
    rows = [_train(i) for i in range(6)]
    data = json.dumps({"name": "train", "rows": rows}, sort_keys=True)
    prompt = "Predict level. Use measured initial values. Error bound for level = 1e-7."
    files = {"events.json": json.dumps([_event(8)], sort_keys=True)}
    for name, clause in (
        ("public", "drive must affect level through a hidden state."),
        ("forbidden", "drive cannot affect level."),
    ):
        files[f"{name}/train.json"] = data
        files[f"{name}/proposer_prompt.txt"] = prompt + " " + clause
    with _lock(root):
        hashes = {k: content_hash(v) for k, v in files.items()}
        info = sealed_write(root / "example.json", {"files": hashes})
        for key, val in files.items():
            dest = root / key
            if dest.parent.is_symlink() or dest.is_symlink():
                raise ValueError("Example paths must not be links")
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                if dest.read_text() != val:
                    raise ValueError(f"Existing file differs at {dest}")
            else:
                # Publish a completed file without overwriting an existing one.
                with NamedTemporaryFile(mode="w", dir=dest.parent) as temp:
                    temp.write(val)
                    temp.flush()
                    dest.hardlink_to(temp.name)
        return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    print(json.dumps(make(parser.parse_args().root), indent=2))
