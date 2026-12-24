"""Identify a checkable, signed response from sealed training graphs only."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import release
from scripts.latent_hybrid import (
    chain,
    early,
    probe,
    replay,
    search,
    traces,
    train,
    worker,
)


def readers(states: list[dict], names: dict, paths: list[list]) -> list[dict]:
    """Prefer a requested signed readout. Keep distinct equally ranked readouts."""
    groups = defaultdict(list)
    for item in states:
        slope = item["direct_slope"]
        if not slope or not math.isfinite(slope) or item["time_constant"] <= 0:
            continue
        src, target = (names[item[k]] for k in ("driver", "target"))
        rank = max(
            (
                int(sign != 0) + 1
                for a, b, sign in paths
                if (src, target) == (a, b) and (not sign or slope * sign > 0)
            ),
            default=0,
        )
        groups[item["hidden"]].append((rank, item))
    return [
        x
        for _, rows in sorted(groups.items())
        for r, x in rows
        if r == max(score for score, _ in rows)
    ]


def cases(parent: Path, docs: list[Path], pins: dict, author: str):
    """Authenticate the incumbent and each still-active initial proposal."""
    method = design.method()
    tasks = train.cohort(method, docs)
    controls = probe.read(parent / "probe", method, tasks, pins["probe"])
    models = list(worker.MODELS)
    first = early.read(parent / "early", method, pins["early"], models)
    recovered = replay.read(
        parent / "recovery", method, pins["early"], pins["recovery"], models
    )
    revised = chain.read(
        parent / "chain", method, pins["recovery"], pins["chain"], models
    )
    if any(x["cases"].keys() != tasks.keys() for x in (first, recovered, revised)):
        raise ValueError("Graphs from different presentations")
    registry = {}
    omitted = {}
    for name, task in tasks.items():
        names = task["binding"]["names"]
        valid = readers(
            controls[name]["states"], names, search.roles(task["binding"]["formal"])
        )
        for item in valid:
            add(registry, task, name, item, None)
        if not valid:
            omitted[name + "/parent"] = "no verified response"
        entry = revised["cases"][name][author]
        selected = first["cases"][name]["arms"][author]
        if not (entry and entry["active"] and selected["suggested"]):
            omitted[name + "/proposal"] = "no active nominated link"
            continue
        bank = ids.read(
            parent / "early" / name / "bank.json", first["cases"][name]["bank"]
        )["value"]
        offered = bank["candidates"][selected["key"]]
        spec = offered["offer"] | {"state": offered["state"]}
        saved = chain.check(
            parent / "chain" / name, entry["checkpoint"], entry["receipt"]
        )
        text, rows = release.packet(design.ROOT / "compiled" / name)
        if content_hash([text, rows]) != saved["record"]["origin"][
            "public"
        ] or not chain.included(offered, saved):
            raise ValueError("Unverified addition")
        item = traces.revised_transfer(saved, spec, [inputs(r) for r in rows])
        if not item or not readers([item], names, []):
            omitted[name + "/proposal"] = "no verified response"
            continue
        add(registry, task, name, item, entry)
    return registry, omitted


def add(registry: dict, task: dict, name: str, item: dict, extra: dict | None):
    names = task["binding"]["names"]
    role = {
        "driver": names[item["driver"]],
        "recipient": names[item["target"]],
        "quantity": item["receiver"],
        "sign": 1 if item["direct_slope"] > 0 else -1,
    }
    if len(set(names.values())) != len(names):
        raise ValueError("Ambiguous names")
    doc = task["document"]
    row = {"case": name, "document": doc, "role": role, "item": item, "extra": extra}
    key = content_hash(row)[:18]
    if key in registry:
        raise ValueError("Duplicate experiment")
    registry[key] = row
