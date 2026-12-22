"""One budgeted fit slot and its independent promotion checks."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_coupled_fit
from scripts.graph_release import locks

from . import numeric, placement, review, system

SLOTS = (0, 1, 0, 1, 0, 1, 0, 1)
LIMIT = 36


def save(root: Path, name: str, key: str, run: Callable[[], dict]):
    """An interrupted CPU slot may resume from its last sealed boundary."""

    def timed():
        start = monotonic()
        t = process_time()
        val = run()
        with (root / "timing.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "part": name,
                        "key": key,
                        "wall": monotonic() - start,
                        "cpu": process_time() - t,
                    }
                )
                + "\n"
            )
        return val

    return locks.stage(root, name, key, timed)


def source(root: Path, name: str, key: str):
    row = sealed_read(root / (name + ".json"))
    if row["plan"] != key:
        raise ValueError("Cross-run checkpoint")
    return row["value"]


def propose(study, grid, m, order, term, slot):
    old = list(range(len(study.team.law.point), len(m["point"])))
    extra = len(m["point"]) if term else None
    model = (
        m
        if term is None
        else {"terms": [*m["terms"], term], "point": [*m["point"], 0.0]}
    )
    coords = placement.block(order, old, slot, extra)
    radii = study.team.ranges(model)[coords]
    for k, j in enumerate(coords):
        if j in old:
            radii[k] = min(radii[k], 0.35 * abs(model["point"][j]))
    if not coords or np.any(radii <= 0):
        return {
            "calls": 0,
            "checkpoints": [],
            "diagnostics": {"status": "no_free_coordinate"},
            "derivative_replays": 0,
        }
    law = numeric.bundle(study.team, model)
    engine = numeric.Engine(law, grid["fit"], coords, radii)
    result = orion_coupled_fit.solve(
        study.rows, law.targets, engine, limit=LIMIT, slot=SLOTS[slot]
    )
    if not engine.calls == result["calls"] <= LIMIT or len(result["checkpoints"]) > 3:
        raise ValueError("Solver ledger mismatch")
    return result | {
        "derivative_replays": engine.forward.calls if engine.forward else 0,
        "coords": coords,
        "steps": radii.tolist(),
        "models": [
            system.shift(model, coords, radii, z) for z in result["checkpoints"]
        ],
    }


def attempt(root, study, grid, base, inc, order, term, slot, pin):
    """Charge a shared fit to each policy but physically run it exactly once."""
    config = locks.plain([pin, grid, base["model"], inc["model"], order, term, slot])
    key = content_hash(config)
    tag = "fit-" + str(slot) + "-" + key[:20]
    sealed_write(root / f"{tag}-intent.json", {"identity": config})
    fit = save(
        root, tag, key, lambda: propose(study, grid, inc["model"], order, term, slot)
    )
    record = {
        "tag": tag,
        "key": key,
        "slot": slot,
        "mode": SLOTS[slot],
        "term": term,
        "calls": fit["calls"],
        "derivative_replays": fit["derivative_replays"],
        "audits": [],
        "integrations": 0,
        "status": fit["diagnostics"].get(
            "stop", fit["diagnostics"].get("status", "returned")
        ),
    }
    eligible = []
    for i, model in enumerate(fit.get("models", [])):

        def audit(q=model):
            result = study.review(q, grid)
            return {
                "model": q,
                "review": result,
                "violations": review.compare(result, base["review"], inc["review"]),
            }

        label = tag + f"-audit{i}"
        data = save(root, label, content_hash([key, model]), audit)
        trial = data["review"]
        record["integrations"] += trial["integrations"]
        record["audits"].append(
            {
                "id": label,
                "nmse": trial.get("report", {}).get("nmse"),
                "violations": data["violations"],
            }
        )
        if not data["violations"]:
            eligible.append({"id": label, "model": model, "review": trial})
    return record, eligible


def decide(study, root, grid, base, inc, pin, order, slots, candidates):
    """Always compare to the incumbent. Never select separately for each event."""
    entries = []
    options = [inc]
    for slot, item in zip(slots, candidates, strict=True):
        term = None if item is None else item["term"]
        result, values = attempt(root, study, grid, base, inc, order, term, slot, pin)
        entries.append(result)
        options.extend(values)
    chosen = min(
        options,
        key=lambda q: (
            round(q["review"]["report"]["nmse"], 12),
            len(q["model"]["terms"]),
        ),
    )
    return {"winner": chosen, "slots": entries}
