"""Assign whole input paths without using target values, event IDs or channel names."""

from __future__ import annotations

from collections import defaultdict
from math import fsum

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_feedback.data import Event, event, prepare

COUNT = 3


def _driver(request: dict) -> Event:
    return event(
        request,
        next(iter(request["inputs"])),
        next(iter(request["initial"])),
        training=False,
    )


def _path(e: Event, origin, span, duration):
    """Quantize the piecewise-linear schedule after removing redundant knots."""
    t = (e.t - e.t[0]) / duration
    v = (e.u - origin) / span
    keep = [0]
    for i in range(1, len(t)):
        while len(keep) >= 2:
            j, k = keep[-2:]
            mid = (t[k] - t[j]) / (t[i] - t[j])
            if abs(v[k] - ((1 - mid) * v[j] + mid * v[i])) > 1.0e-11:
                break
            keep.pop()
        keep.append(i)
    time = np.rint(1.0e10 * t[keep]).astype(np.int64)
    u = np.rint(1.0e10 * v[keep]).astype(np.int64)
    return tuple(map(int, time)), tuple(map(int, u))


def _characteristics(path):
    """Scale-free variation, time spent away from rest, excursion and geometry."""
    t, u = (np.asarray(x, dtype=float) for x in path)
    u -= u[0]
    mag = np.max(abs(u))
    z = u / mag
    dt = np.diff(t) / t[-1]
    energy = float(dt @ (z[:-1] ** 2 + z[:-1] * z[1:] + z[1:] ** 2) / 3.0)
    return round(float(sum(abs(np.diff(z)))), 9), round(energy, 9), float(mag)


def design(requests: list[dict]) -> dict:
    """Partition nonconstant schedules into triplets similar in shape and energy.

    Constants are never split. They establish feasibility in every fitting set.
    The polarity convention uses the command design alone. If the complete design
    is reflection-symmetric, keep reflected requests in the same group.
    """
    events = [_driver(r) for r in requests]
    if not events:
        raise ValueError("No input schedules")
    duration = max(e.t[-1] - e.t[0] for e in events)
    origin = fsum(float(e.u[0]) for e in events) / len(events)
    span = max(float(np.max(abs(e.u - origin))) for e in events)
    if not 0 < span < np.inf or not 0 < duration < np.inf:
        raise ValueError("Invalid command support")
    positive = [_path(e, origin, span, duration) for e in events]
    negative = [(t, tuple(-x for x in u)) for t, u in positive]
    x, y = sorted(positive), sorted(negative)
    if x == y:
        paths = [min(a, b) for a, b in zip(positive, negative, strict=True)]
    else:
        paths = positive if x < y else negative
    groups = defaultdict(list)
    anchor = []
    for i, (t, u) in enumerate(paths):
        if not t[-1]:
            raise ValueError("Schedule too short for grouping precision")
        if min(u) == max(u):
            anchor.append(i)
        else:
            groups[t, u].append(i)
    if not anchor or len(groups) < COUNT:
        raise ValueError("Need constant preparation and three varying command groups")
    allocation = [[] for _ in range(COUNT)]
    # Keep neighbouring paths in separate folds. Balance event counts first
    # and sum of absolute excursions second, without using any responses.
    sorted_paths = sorted(groups, key=lambda g: (_characteristics(g), g))
    loads = [(0, 0.0, i) for i in range(COUNT)]
    for j in range(0, len(sorted_paths), COUNT):
        for path, (weight, total, k) in zip(
            sorted_paths[j : j + COUNT], sorted(loads), strict=False
        ):
            idx = groups[path]
            variation, energy, mag = _characteristics(path)
            allocation[k].append(
                {
                    "key": content_hash(path),
                    "indices": idx,
                    "variation": variation,
                    "energy": energy,
                    "excursion": mag / 1.0e10,
                }
            )
            loads[k] = (weight + len(idx), total + mag, k)
    return {"anchors": anchor, "blocks": allocation}


def partition(rows: list[dict]) -> dict:
    """Use measured responses only to check the role contract before partitioning."""
    prepare(rows)
    return design([inputs(r) for r in rows])


def complement(rows, block):
    """Materialize only the fitting records for this block."""
    removed = {i for group in block for i in group["indices"]}
    return [row for i, row in enumerate(rows) if i not in removed]


def problem(rows: list[dict]) -> list[dict]:
    """Role-only numerical problem, preserving every sample, time and start.

    Canonicalize *within* the inner fitting subset. The two model APIs use
    identifiers only for serialization and the role labels only as dictionary keys.
    """
    source, target, *_ = prepare(rows)
    ordered = sorted(
        rows, key=lambda e: (e["time"], e["inputs"][source], e["targets"][target])
    )
    return [
        {
            "trajectory_id": f"train_{i:04d}",
            "time": row["time"],
            "inputs": {"drive": row["inputs"][source]},
            "targets": {"output": row["targets"][target]},
            "auxiliaries": {},
            "covariates": {},
        }
        for i, row in enumerate(ordered)
    ]


def request(r):
    """Translate only a validated singleton forecast request into the role interface."""
    _driver(r)
    return {
        "time": r["time"],
        "initial": {"output": next(iter(r["initial"].values()))},
        "inputs": {"drive": next(iter(r["inputs"].values()))},
        "auxiliaries": {},
        "covariates": {},
    }
