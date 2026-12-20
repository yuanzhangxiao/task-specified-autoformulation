"""Outcome-free whole-schedule grouping and blocked event assignment."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from autoformalism.staged_topology import content_hash

COUNT = 3


def _key(e: dict, duration: float, amplitude: float) -> str:
    t = np.asarray(e["time"], float)
    x = np.asarray(next(iter(e["inputs"].values())), float)
    if t.ndim != 1 or x.shape != t.shape or not np.all(np.diff(t) > 0):
        raise ValueError("Expected an increasing command grid")
    # The two polarities of a shape belong in the same holdout.
    sign = np.sign(x[np.argmax(np.abs(x))])
    units = 10**10
    z = np.rint(x / amplitude * sign * units).astype(np.int64)
    h = np.rint((t - t[0]) / duration * units).astype(np.int64)
    return content_hash([h.tolist(), z.tolist()])


def blocks(rows: list[dict]) -> list[list[int]]:
    """Inputs only. Pack the largest groups first, ties by normalized design hash."""
    if not rows or any(len(e["inputs"]) != 1 for e in rows):
        raise ValueError("Need one input")
    duration = max(float(e["time"][-1] - e["time"][0]) for e in rows)
    amplitude = max(
        float(np.max(np.abs(next(iter(e["inputs"].values()))))) for e in rows
    )
    if not (0 < duration < np.inf and 0 < amplitude < np.inf):
        raise ValueError("No finite design variation")
    groups = defaultdict(list)
    for i, e in enumerate(rows):
        groups[_key(e, duration, amplitude)].append(i)
    if len(groups) < COUNT:
        raise ValueError("Need at least three distinct command blocks")
    folds = [[] for _ in range(COUNT)]
    for k in sorted(groups, key=lambda name: (-len(groups[name]), name)):
        min(folds, key=len).extend(groups[k])
    return [sorted(v) for v in folds]


def subsets(rows: list[dict]) -> dict[str, tuple[list[dict], list[int]]]:
    parts = blocks(rows)
    return {
        f"inner-{i}": ([r for j, r in enumerate(rows) if j not in test], test)
        for i, test in enumerate(parts)
    } | {"refit": (rows, [])}
