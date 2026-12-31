"""Training-only profile of the fixed choices. Never used in the selector."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.scratch_transfer import registry

from . import backup, models, preflight, solver, statistics, study

PRIMARY = ("routed", "polish", "direct", "compact")


def describe(t, point):
    """Describe the declared rather than inferred physical state coordinates."""
    summary = {
        "primary": backup.name(point),
        "training_nmse": point["result"]["loss"] if point else None,
        "size": list(solver.size(point)) if point else None,
        "equations": models.equations(t.brief, point),
        "boundary": preflight.signs(t, point),
    }
    if not point or "model" not in point:
        return summary | {"history": None}
    result = preflight.history(t, point["model"])
    if result["bound"] > summary["training_nmse"] + max(
        1e-10, summary["training_nmse"] * 1e-9
    ):
        raise ValueError("Declared input floor exceeds realized fit error")
    return summary | {"history": result}


def _one(t, folder, tag, pin, cache):
    mode = tag.split(".")[0]
    file = folder / "models" / (mode + ".json")
    model = p.load(file, pin)
    if model["arm"] != tag:
        raise ValueError("Unmatched assessment input")
    key = backup.name(model["selected"])
    if key not in cache:
        cache[key] = describe(t, model["selected"])
    return cache[key] | {"supported": model["supported"], "model": pin}


def run(panel: Path, protected: Path, root: Path, pin: str) -> dict:
    """Never read an outcome or schedule. Evaluate every applicable repetition."""
    lock = p.load(root / "training/lock.json", pin)
    if lock["method"] != study.version() or lock["arms"] != study.registered():
        raise ValueError("Unregistered models")
    results = {}
    totals = {arm: Counter() for arm in PRIMARY}
    for key, item in registry.cases(panel, lock["manifest"]).items():
        registry.packet_identity(panel, item)
        packet, _ = registry.public_paths(panel, item)
        t = training.receive(packet)
        cache = {}
        methods = {}
        for arm in PRIMARY:
            for label in statistics.labels(arm):
                job = key + "/" + label.split(".")[1]
                folder = (protected if arm == "routed" else root) / "fits" / job
                current = lock["jobs"][job]
                model = _one(t, folder, label, current["models"][label], cache)
                if arm != "routed" and model["primary"] != current["primary"][label]:
                    raise ValueError("Mismatch at deployment")
                if arm == "routed" and model["history"]:
                    receipt = p.load(
                        root / "fits" / job / "result.json", current["result"]
                    )
                    if not isclose(
                        receipt["panel"]["before"]["bound"],
                        model["history"]["bound"],
                        abs_tol=1e-13,
                    ):
                        raise ValueError("Different input audit")
                methods[label] = model
                totals[arm][model["boundary"]["status"]] += 1
        results[key] = {"roles": t.brief.keys, "units": t.data.info, "models": methods}
    content = {
        "training": pin,
        "runtime": {
            s.name: ids.sha(s) for s in (Path(__file__), Path(preflight.__file__))
        },
        "systems": results,
        "boundary": {k: dict(v) for k, v in totals.items()},
    }
    sha = ids.write(root / "analysis/profiles.json", content)[ids.DIGEST]
    return {"profiles": sha, "boundary": content["boundary"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for n in ("panel", "protected", "root"):
        parser.add_argument(n, type=Path)
    parser.add_argument("pin")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
