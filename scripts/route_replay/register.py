"""Pin earlier training-only construction manifests before route recovery."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids

from . import study


def register(pilot: Path, fits: str, out: Path, rubric: str | None = None) -> dict:
    """Treat this as a new custody step for jobs that stopped before revision."""
    if out.resolve().is_relative_to(pilot.resolve()):
        raise ValueError("Keep the original study read-only")
    if rubric is not None and not re.fullmatch("[0-9a-f]{64}", rubric):
        raise ValueError("The optional external rubric must be a SHA-256 digest")
    roster = ids.read(pilot / "fit_status.json", fits)
    prompts = Counter()
    pins = {}
    for key in roster["tasks"]:
        path = pilot / "tasks" / study.safe(key)
        prompts[ids.sha(path / "public/packet/proposer_prompt.txt")] += 1
        source = sealed_read(path / "fit/run/construction/portable/manifest.json")
        if source["training_only"] is not True:
            raise ValueError("Expected a training-only numerical comparison")
        pins[key] = source[ids.DIGEST]
    if not pins:
        raise ValueError("Empty roster")
    return ids.write(
        out,
        {
            "fits": fits,
            "portables": pins,
            "public_prompts": dict(prompts),
            "rubric": rubric,
        },
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--pilot", type=Path, required=True)
    args.add_argument("--fits", required=True)
    args.add_argument("--rubric")
    args.add_argument("--out", type=Path, required=True)
    print(register(**vars(args.parse_args()))[ids.DIGEST])
