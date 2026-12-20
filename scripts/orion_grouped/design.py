"""Inner schedules. Preserve the prior allocation even without a whole flat event."""

from __future__ import annotations

from collections import defaultdict
from math import fsum

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import plateau
from scripts.orion_feedback.data import prepare
from scripts.orion_nested import blocks, scratch
from scripts.orion_selection import phase


def evidence(rows: list[dict]) -> str | None:
    """Run on just one fitting set. Never inherit evidence from a larger one."""
    data, _ = phase._oriented(prepare(rows)[3])
    test = plateau.qualify(data)
    if test["previously_triggered"]:
        return "whole"
    return "segment" if test["trigger"] else None


def _changing(rows: list[dict]) -> list[list[dict]]:
    """The same polarity, quantization and triplet order as blocks.design.

    The frozen implementation rejects a zero-length anchors list. Retain
    its physical paths and load accounting here without adding a dummy input.
    """
    events = [blocks._driver(inputs(r)) for r in rows]
    duration = max(e.t[-1] - e.t[0] for e in events)
    origin = fsum(float(e.u[0]) for e in events) / len(events)
    span = max(float(np.max(abs(e.u - origin))) for e in events)
    if not 0 < span < np.inf or not 0 < duration < np.inf:
        raise ValueError("Invalid command support")
    paths = [blocks._path(e, origin, span, duration) for e in events]
    other = [(t, tuple(-x for x in u)) for t, u in paths]
    if sorted(paths) == sorted(other):
        paths = [min(a, b) for a, b in zip(paths, other, strict=True)]
    elif sorted(other) < sorted(paths):
        paths = other

    groups = defaultdict(list)
    for i, (t, u) in enumerate(paths):
        if not t[-1] or min(u) == max(u):
            raise ValueError("Ambiguous varying input at grouping precision")
        groups[t, u].append(i)
    n = blocks.COUNT
    if len(groups) < n:
        raise ValueError("Need three varying command groups")
    ordered = sorted(groups, key=lambda p: (blocks._characteristics(p), p))
    load = [(0, 0.0, k) for k in range(n)]
    parts = [[] for _ in load]
    for i in range(0, len(ordered), n):
        for path, (count, total, k) in zip(
            ordered[i : i + n], sorted(load), strict=False
        ):
            variation, energy, size = blocks._characteristics(path)
            parts[k].append(
                {
                    "key": content_hash(path),
                    "indices": groups[path],
                    "variation": variation,
                    "energy": energy,
                    "excursion": size / 1e10,
                }
            )
            load[k] = count + len(groups[path]), total + size, k
    return parts


def design(rows: list[dict]) -> tuple[dict, dict]:
    """Return the original (plan, work) shape, with an optional empty anchor set.

    Reject an unsupported inner complement before starting any fits. Callers
    use the prior qualified training risk for insufficient design or evidence.
    """
    source = prepare(rows)[0]
    if any(np.ptp(r["inputs"][source]) == 0 for r in rows):
        plan, work = scratch.design(rows)
    else:
        allocation = _changing(rows)
        work = {}
        for block in allocation:
            fit = blocks.problem(blocks.complement(rows, block))
            key = content_hash(fit)
            if key in work:
                raise ValueError("Repeated inner fitting subset")
            work[key] = fit
        plan = {
            "anchors": [],
            "blocks": allocation,
            "problems": list(work),
            "training": content_hash(rows),
        }
    modes = [evidence(work[k]) for k in plan["problems"]]
    if None in modes:
        raise ValueError("Insufficient sustained evidence in an inner complement")
    return plan, work
