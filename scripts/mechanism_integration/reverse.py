"""Independently rebuild the deployment lock in reverse order for release parity."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.joint_construction import deploy, validation_packet
from scripts.model_discovery import forecast, inputs, pipeline

from . import pools, prepare, registry


def rebuild(root: Path, pin: str, pilot: Path) -> str:
    """Load training receipts and enrollment in reverse order."""
    folder = root / "development"
    book = ids.read(folder / "lock.json", pin)
    matrix = ids.read(root / "training/lock.json", book["selection"])
    roster = prepare.roster(root / "entry", matrix["manifest"])
    pilot_cases = read_json(pilot / "intake.json")["packets"]
    cases = {}
    for k in sorted(roster, reverse=True):
        descriptor = roster[k]
        task = pilot_cases[k]
        names = {}
        for mode in reversed(prepare.CONDITIONS):
            raw, req = prepare.paths(root / "entry", k, mode)
            dest = pools.location(root / "training", mode, k)
            tag = matrix["cases"][mode][k]
            t, r = forecast.model(raw, dest, tag)
            if (
                task["system"] != descriptor["system"]
                or r["inputs"] != inputs.fingerprint(raw, req)
                or r["inputs"]["training"] != task["files"]
                or r["inputs"] != descriptor["conditions"][mode]
            ):
                raise ValueError("Inconsistent deployment source")
            names[mode] = tag
        cases[descriptor["prompt"] + "/full"] = task | {
            "packet": k,
            "choices": list(registry.CHOICES),
            "scales": t.data.info["sd"],
            "selections": names,
        }
    base = {
        "selection": book["selection"],
        "tasks": cases,
        "phase": deploy.SEMANTICS,
        "events": validation_packet.EVENTS,
        "evaluator": ids.sha(Path(validation_packet.__file__)),
        "runtime": registry.runtime(),
        "primary": "hybrid/" + pipeline.MAIN,
        "fallback": ["persistence"],
    }
    if not roster or len(cases) != len(roster) or ids.content_hash(base) != pin:
        raise ValueError("Different deployment lock in reverse")
    return ids.write(folder / "reversed.json", {"lock": pin})[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("pilot", type=Path)
    print(rebuild(**vars(p.parse_args())))
