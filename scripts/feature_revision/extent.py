"""Attribute paired gains to the accepted equation changes, without reranking."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read

from . import assessment, depth, ledger, sensitivity

BEFORE, AFTER = assessment.BEFORE, depth.SUPPORTED
LEVELS = ("stop", "all_refits", "same_states", "supported")


def band(changes: Iterable[tuple[float, float]], width: float = 0.1) -> dict:
    """Exact net gain in complete features over a common tolerance multiplier.

    A feature passes iff its largest normalized error is at most the multiplier.
    Include both endpoints and process coincident jumps together.
    """
    if not 0 < width < 1:
        raise ValueError("Expected a positive fractional width below one")
    lo, hi = 1 - width, 1 + width
    steps = Counter()
    for old, new in changes:
        for threshold, weight in ((old, -1), (new, 1)):
            if not threshold >= 0:
                raise ValueError("Invalid normalized error")
            if threshold <= hi:
                steps[max(threshold, lo)] += weight
    value = minimum = maximum = steps.pop(lo, 0)
    start, areas = lo, []
    for t, jump in sorted(steps.items()):
        areas.append((t - start) * value)
        value += jump
        minimum, maximum = min(minimum, value), max(maximum, value)
        start = t
    areas.append((hi - start) * value)
    return {
        "minimum": minimum,
        "maximum": maximum,
        "average": math.fsum(areas) / (hi - lo),
    }


def _refit_work(folder: Path, data: dict) -> tuple[int, int]:
    """The full refit stage is a prefix of each supported search."""
    trial = data["decisions"][AFTER]
    tags = trial["slots"]
    refits = [tag for tag in tags if tag.endswith("-refit")]
    if tags[: len(refits)] != refits:
        raise ValueError("Refits must precede edits")
    pick = trial["selected"]
    if pick and pick["mode"] == "refit" and tags != refits:
        raise ValueError("Search continued past successful refit")
    calls = 0
    for tag in refits:
        saved = sealed_read(folder / (tag + ".json"))
        entry = saved["value"]
        if (
            saved["artifact_sha256"] != data["receipts"][tag]
            or entry["mode"] != "refit"
            or entry["tag"] != tag
        ):
            raise ValueError("Mismatched refit receipt")
        calls += entry["calls"]
    return len(refits), calls


def contribution(folder: Path, packet: dict, data: dict, stats: dict) -> dict:
    """Describe the fixed winner. Vetoing an added state incurs the full cost."""
    arm = packet["arms"][AFTER]
    c = arm["counts"]
    if stats["arms"][AFTER] != arm["id"]:
        raise ValueError("Different selected forecast")
    a, b = [sensitivity.distances(stats["scores"][key]) for key in (BEFORE, arm["id"])]
    if a.keys() != b.keys():
        raise ValueError("Unmatched observations")
    n, calls = _refit_work(folder, data)
    if n > c["fits"] or calls > c["calls"]:
        raise ValueError("Inconsistent fit accounting")
    level = 0
    if c["changed"]:
        delta = c["terms"], c["added_states"], c["constants"]
        level = {(0, 0, 0): 1, (1, 0, 1): 2, (1, 1, 2): 3}.get(delta)
        if level is None or (level == 1) != (arm["mode"] == "refit"):
            raise ValueError("Unexpected model complexity")
    return {
        "level": level,
        "refits": (n, calls),
        "changes": [(a[k], b[k]) for k in a if a[k] != b[k]],
        "packet": packet,
    }


def summarize(rows: dict) -> dict:
    """Refit-only and two nested allowances for interpreting the fixed results."""
    if not rows:
        raise ValueError("Empty cohort")
    summary = {}
    for level, label in enumerate(LEVELS):
        costs, entries, changes = Counter(), {}, []
        for key, item in rows.items():
            packet = item["packet"]
            keep = level >= item["level"]
            choice = packet["arms"][AFTER if keep else BEFORE]
            entries[key] = packet | {"arms": packet["arms"] | {AFTER: choice}}
            if keep:
                changes.extend(item["changes"])
            costs.update(
                {
                    k: choice["counts"][k]
                    for k in (
                        "changed",
                        "gained",
                        "lost",
                        "terms",
                        "added_states",
                        "constants",
                    )
                }
            )
            work = packet["arms"][AFTER]["counts"]
            if level == 1:
                costs.update(fits=item["refits"][0], calls=item["refits"][1])
            elif level >= 2:
                costs.update(fits=work["fits"], calls=work["calls"])
        variants, groups = ledger.collapse(entries)
        summary[label] = {
            "fits": costs["fits"],
            "calls": costs["calls"],
            **costs,
            "nmse": ledger.paired(variants, AFTER)["mean"],
            "datasets_nmse": ledger.paired(groups, AFTER)["mean"],
            **band(changes),
        }
    return summary
