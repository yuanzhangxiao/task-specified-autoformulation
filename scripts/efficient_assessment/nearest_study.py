"""Verify accelerated nearest forecasts on every public training split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.staged_topology import content_hash
from scripts.competing_hypotheses import grammar, numerics, proximity, selection
from scripts.ordered_assessment.storage import array_digest

from . import nearest, protocol

SEED = 864301


def audit(program: grammar.Program, f: numerics.Fold, o: nearest.Outcome) -> dict:
    """Validate the per-graph exclusion floor on every rival at every rate."""
    trials = selection.solver(f)
    count = positive = 0
    gap = float("inf")
    for i, h in enumerate(program.bank):
        if not h.fails:
            continue
        floor = o.floors[i]
        for p in trials(h.choice):
            d = np.concatenate(
                [
                    (
                        (p.values[s][~f.fit, 1:] - o.reference.values[s][~f.fit, 1:])
                        / f.scales[s]
                    ).ravel()
                    for s in f.starts
                ]
            )
            count += 1
            positive += int(floor > 0)
            gap = min(gap, float(np.linalg.norm(d)) - floor)
    if gap < 0 or not np.isfinite(gap):
        raise ArithmeticError("Distance certificate failed")
    return {"settings": count, "positive": positive, "minimum_slack": gap}


def signature(d: proximity.Design) -> list[dict]:
    return [
        {
            "name": p.name,
            "opposes": sorted(p.fails),
            "deletion": p.deletion,
            "prediction": array_digest(p.mean),
        }
        for p in d.points
    ]


def evaluate(task, rows, i: int, j: int, timing: Path) -> dict:
    p = grammar.compile_program(task)
    orders = nearest.ORDERS
    k = (2 * i + j) % len(orders)
    times = {}
    results = {}
    for order in (*orders[k:], *orders[:k]):
        t = protocol.clock()
        f = numerics.split(task, rows, j)
        results[order] = nearest.build(p, f, order, (SEED, i, j, 2))
        times[order] = protocol.elapsed(t)
    root = results["full"]
    menu = signature(root.design)
    for outcome in results.values():
        if signature(outcome.design) != menu or any(
            left.meta != right.meta
            for left, right in zip(
                root.design.points, outcome.design.points, strict=True
            )
        ):
            raise AssertionError("Nearest responses changed")
    if (
        results["random"].floors != results["priority"].floors
        or results["priority"].counts["trials"] > results["random"].counts["trials"]
    ):
        raise AssertionError("Different screens or avoidable forecast evaluations")
    t = protocol.clock()
    report = audit(p, numerics.split(task, rows, j), results["priority"])
    times["audit"] = protocol.elapsed(t)
    record = {
        "index": [i, j],
        "menu": menu,
        "audit": report,
        "arms": {k: v.counts for k, v in results.items()},
    }
    atomic_json(timing, {"result_sha256": content_hash(record), "timing": times})
    return record


def verify(saved: dict, new: dict) -> int:
    """Use saved scores only after construction, including order and all means."""
    if (
        new["tasks"].keys() != saved["tasks"].keys()
        or not new["tasks"]
        or saved["config"]["method"] != new["config"]["method"]
    ):
        raise ValueError("Different public designs")
    total = 0
    for name, pair in saved["tasks"].items():
        for a, b in zip(pair, new["tasks"][name], strict=True):
            if a["index"] != b["index"] or any(
                p != {k: t for k, t in q.items() if k != "prior"}
                for p, q in zip(b["menu"], a["menu"], strict=True)
            ):
                raise ValueError("Changed forecast, graph, or order")
            total += len(b["menu"])
    return total


def run(**kwargs) -> dict:
    return protocol.public_study(
        **kwargs,
        config={"name": "closest_fit_1", "seed": SEED, "orders": nearest.ORDERS},
        code=protocol.identity(
            ("nearest_study", "nearest", "queries", "shared", "envelope"),
            ("competing_hypotheses/proximity",),
        ),
        evaluate=evaluate,
    )


if __name__ == "__main__":
    print(json.dumps(run(**protocol.cli(__doc__))))
