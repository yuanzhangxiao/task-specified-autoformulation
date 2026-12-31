"""Report supported requirements and empirical input conflicts independently.

This is a read-only check on the final trained primary. No forecast is needed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import fsum, isfinite
from pathlib import Path

from autoformalism.fitting.public_fitting import _source_identity
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import screen
from scripts.independent_verifier import training
from scripts.model_discovery import inputs

from . import preflight, profiles, single


def assess(row: dict) -> dict:
    """Never conflate a public obligation with an undeclared input dependency."""
    formal = row["supported"]
    if type(formal) is not bool:
        raise ValueError("Invalid formal status")
    base = {
        "primary": row["primary"],
        "formal_support": formal,
        "training_nmse": row["training_nmse"],
        "boundary": row["boundary"]["status"],
    }
    h = row["history"]
    if h is None:
        return base | {"status": "unassessed", "floor": None, "examples": []}
    loss, bound = row["training_nmse"], h["bound"]
    floors = h["by_target"]
    if (
        not all(isfinite(x) and x >= 0 for x in (loss, bound, *floors.values()))
        or fsum(floors.values()) != bound
        or bound > loss + max(1e-10, loss * 1e-9)
    ):
        raise ValueError("Inconsistent history floor")
    margin = screen.margin(loss)
    signals = []
    for link in h["conditional"]:
        src, dst, effect = link["source"], link["target"], link["bound"]
        if not 0 <= effect <= floors[dst] + 1e-11:
            raise ValueError("Invalid matched effect")
        if effect <= 0:
            continue
        w = link["largest"]
        signals.append(
            {
                "input": h["roles"][src],
                "target": h["roles"][dst],
                "floor": effect,
                "material": effect > margin,
                "matched_pairs": link["pairs"],
                "example": w,
                "gap": w["high"] - w["low"],
            }
        )
    if any(x["material"] for x in signals):
        status = "material_input_conflict"
    elif bound > margin:
        status = "material_floor_without_single_driver"
    elif bound > 0:
        status = "below_or_at_threshold"
    else:
        status = "no_conflict_detected"
    return base | {
        "status": status,
        "floor": bound,
        "by_target": {h["roles"][y]: v for y, v in floors.items()},
        "threshold": margin,
        "examples": sorted(signals, key=lambda q: -q["floor"]),
    }


def primary(packet: Path, root: Path, pin: str) -> dict:
    """Authenticate a combined deployment and reproduce its training diagnostic."""
    point = ids.read(root / "result.json", pin)
    plan = ids.read(root / "plan.json", point["plan"])
    cfg = point["specification"]
    if (
        cfg != plan["config"]
        or cfg["kind"] != single.KIND
        or point["mode"] != "combined"
        or plan["source"] != _source_identity()
        or plan["code"] != single.sources()
        or cfg["packet"] != packet.name
        or cfg["inputs"]["training"] != inputs.files(packet)
    ):
        raise ValueError("Incompatible training record")
    t = training.receive(packet)
    description = single.describe(t, point) | {"plan": point["plan"]}
    ids.check(
        ids.read(root / "description.json", point["description"]),
        ids.content_hash(description),
    )
    report = profiles.describe(t, point["selected"])
    return assess(report | {"supported": point["supported"]})


def panel(root: Path, pin: str) -> dict:
    """Audit existing profiles without forecast questions, outcomes or scoring."""
    saved = ids.read(root / "analysis/profiles.json", pin)
    expected = {
        Path(m.__file__).name: ids.sha(Path(m.__file__)) for m in (profiles, preflight)
    }
    if saved["runtime"] != expected or not saved["systems"]:
        raise ValueError("Changed or absent profiles")
    counts = {}
    cases = {}
    for case, record in sorted(saved["systems"].items()):
        if not record["models"]:
            raise ValueError("No primary models")
        cases[case] = {}
        for label, model in record["models"].items():
            result = assess(model)
            cases[case][label] = result
            arm = label.split(".")[0]
            key = "supported" if result["formal_support"] else "unsupported"
            counts.setdefault(arm, {}).setdefault(key, Counter())[result["status"]] += 1
    return {"training": saved["training"], "counts": counts, "cases": cases}


def run(root: Path, pin: str, dest: Path, *, packet: Path | None = None, verify=False):
    """Write an immutable report outside the model and packet directories."""
    single._separate(dest, root, *([packet] if packet else []))
    answer = primary(packet, root, pin) if packet else panel(root, pin)
    code = {
        Path(m).name: ids.sha(Path(m))
        for m in (__file__, profiles.__file__, preflight.__file__, screen.__file__)
    }
    payload = {"source": code, "input": pin, "report": answer}
    path = dest / "pathways.json"
    tag = ids.content_hash(payload)
    if verify:
        ids.read(path, tag)
    else:
        ids.write(path, payload)
    return {"audit": tag, "summary": answer if packet else answer["counts"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(required=True)
    for name in ("model", "panel"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        if name == "model":
            cmd.add_argument("packet", type=Path)
        cmd.add_argument("root", type=Path)
        cmd.add_argument("pin")
        cmd.add_argument("dest", type=Path)
        cmd.add_argument("--verify", action="store_true")
    print(json.dumps(run(**vars(cli.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
