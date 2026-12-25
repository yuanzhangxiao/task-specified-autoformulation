"""Score every previously locked panel, preserving the signed comparison inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import compare, evaluate, evidence, freeze, study, switch_scores


def run(root: Path, pin: str) -> dict:
    """Pass no accuracy or case labels back to the numerical search."""
    controls = freeze.verify(root, pin)
    sources = []
    findings = {}
    for label in study.enrollment(root):
        prior = controls[label]
        data, dest = freeze.paths(root, label)
        score = evaluate.evaluate(data, dest, prior["issued"])
        source = evidence.Source(data, dest, score, prior["standalone"])
        sources.append((source, prior["stopping"]))
        findings[label] = score
    a = compare.run([s for s, _ in sources], root / "fresh-summary.json")
    switch = switch_scores.table(sources) | {
        "evidence": [s.pin() | {"transfer": p} for s, p in sources],
        "version": ids.sha(Path(switch_scores.__file__)),
    }
    b = ids.write(root / "fresh-switch.json", switch)[ids.DIGEST]
    return ids.write(
        root / "outcomes.json",
        {
            "lock": pin,
            "panels": findings,
            "primary": a,
            "stopping": b,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lock")
    args = p.parse_args()
    print(json.dumps(run(args.root, args.lock), indent=2))
