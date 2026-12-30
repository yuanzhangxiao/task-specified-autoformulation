"""Necessary trajectory equalities implied by the declared differential graph.

Condition on all observed starts and covariates. Equal prefixes mean both
endpoints of every applied linear segment agree. This conservative partition
can miss matches on different grids, but it cannot count the same residual
twice. Separately reported conditional bounds must never be added together.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import fsum, isfinite

from scripts.feedback_paths import graph
from scripts.function_revision import screen
from scripts.independent_verifier.training import Training


def ancestors(edges: set[tuple[str, str]], target: str) -> set[str]:
    """Reverse reachability, including the receiver and arbitrary feedback."""
    known = {target}
    while more := {s for s, t in edges if t in known} - known:
        known |= more
    return known


def _prefixes(t: Training, supplied: tuple[str, ...]):
    """Intern prefixes within event-independent numeric equivalence classes."""
    names = t.brief.keys
    index = {}
    for i, row in enumerate(t.rows):
        starts = tuple(row["targets"][names[a]][0] for a in t.brief.y)
        fixed = tuple(sorted(row["covariates"].items()))
        values = row["inputs"] | row["auxiliaries"]
        drivers = [values[names[a]] for a in supplied if names[a] in values]
        if any(names[a] not in values | row["covariates"] for a in supplied):
            raise ValueError("Unmatched supplied history")
        key = (starts, fixed)
        for j, time in enumerate(row["time"]):
            token = (key, time, tuple(v[j] for v in drivers))
            key = index.setdefault(token, len(index))
            if j:
                yield key, i, j


def _floor(t: Training, target: str, supplied: tuple[str, ...]) -> dict:
    """Project on disjoint equality classes under the registered rollout loss."""
    name = t.brief.keys[target]
    scale = t.data.info["sd"][name]
    groups = defaultdict(list)
    for key, i, j in _prefixes(t, supplied):
        row = t.rows[i]
        weight = 1.0 / (len(t.rows) * len(t.brief.y) * (len(row["time"]) - 1))
        groups[key].append((row["targets"][name][j], weight, i, j))
    points, pairs, largest = [], set(), None
    for rows in groups.values():
        if len(rows) < 2:
            continue
        low = min(rows)
        high = max(rows)
        if low[0] == high[0]:
            continue
        total = fsum(w for _, w, *_ in rows)
        centered = [((y - low[0]) / scale, w) for y, w, *_ in rows]
        mean = fsum(y * w for y, w in centered) / total
        points.append(fsum(w * (y - mean) ** 2 for y, w in centered))
        pairs.update((a[2], b[2]) for a, b in combinations(rows, 2) if a[0] != b[0])
        gap = (high[0] - low[0]) / scale
        if largest is None or gap > largest["gap_sd"]:
            largest = {
                "low_index": low[2],
                "high_index": high[2],
                "sample": low[3],
                "time": t.rows[low[2]]["time"][low[3]],
                "gap_sd": gap,
                "low": low[0],
                "high": high[0],
            }
    return {
        "bound": fsum(points),
        "pairs": len(pairs),
        "distinct_classes": len(points),
        "largest": largest,
    }


def audit(t: Training, model: dict, loss: float) -> dict:
    """Diagnose a missing route only under an exact shared-preparation design."""
    if loss < 0 or not isfinite(loss):
        raise ValueError("Invalid incumbent loss")
    b = t.brief
    if (
        t.noisy
        or not t.measured.all()
        or b.task.initialization != "common_hidden_preparation"
    ):
        return {"status": "unsupported_measurements", "bound": None, "witnesses": []}
    edges = graph.restore(b, model).edges
    by_target, drivers = {}, []
    for y in b.y:
        scope = ancestors(edges, y)
        supplied = tuple(u for u in b.u if u in scope)
        by_target[y] = {"supplied": list(supplied), **_floor(t, y, supplied)}
        for u in b.u:
            if u in scope or b.keys[u] in t.rows[0]["covariates"]:
                continue
            one = _floor(t, y, tuple(s for s in b.u if s != u))
            if one["bound"] > by_target[y]["bound"] + 1e-11:
                raise ArithmeticError("Conditional bound exceeds the full projection")
            drivers.append({"source": u, "target": y, **one})
    floor = fsum(v["bound"] for v in by_target.values())
    threshold = screen.margin(loss)
    ordered = sorted(drivers, key=lambda d: -d["bound"])
    return {
        "status": "checked",
        "bound": floor,
        "by_target": by_target,
        "threshold": threshold,
        "conditional": ordered,
        "witnesses": [d for d in ordered if d["bound"] > threshold],
    }


def explain(report: dict | None) -> dict:
    """Recount the original local perturbation screen without changing it."""
    if report is None:
        return {"stage": "no_graph"}
    gate = report["gate"]
    check = report.get("diagnostic", {})
    loc = check.get("locations", [])
    means = {k: fsum(v) / len(v) for k, v in check.get("base", {}).items()}
    best = min(loc, key=lambda a: a["mean"], default=None)
    return {
        "stage": gate["reason"],
        "stable_refit": report["slots"][0]["progress"]["stable"]
        if report["slots"]
        else None,
        "locations": len(loc),
        "within_sample": sum(
            row["distinct_gain"] > screen.margin(means["keep"]) for row in loc
        ),
        "passed_keep": sum(r["checks"]["keep"]["passes"] for r in loc),
        "passed_refit": sum(r["checks"]["refit"]["passes"] for r in loc),
        "means": means,
        "best": best,
        "paired": {}
        if not best
        else {
            k: [a - b for a, b in zip(v, best["events"], strict=True)]
            for k, v in check["base"].items()
        },
    }
