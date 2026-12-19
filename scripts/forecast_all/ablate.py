"""Matched prediction routes on a fixed cohort without additional fitting."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean

# Each successive rule enables one more source. Simulate availability only.
STAGES = (
    "persistence",
    "response_reference",
    "original",
    "protected_revision",
    "saved_fit",
    "refined_checkpoint",
    "additional_fit",
)


def routes(status: dict[str, str]) -> dict[str, str]:
    """Choose from status alone. Failed attempts keep the previous fallback."""
    issued = {"forecast", "undefined_normalization"}
    if status.get("persistence") not in issued or set(status.values()) - (
        issued | {"failed"}
    ):
        raise ValueError("Unexpected attempt ledger")
    chosen = "persistence"
    result = {}
    for k in STAGES:
        if status.get(k) in issued:
            chosen = k
        result[k] = chosen
    return result


def comparison(events: list[dict]) -> list[dict]:
    """Keep the same requests, starting values, and simulated alternatives."""
    series = []
    for e in events:
        chosen = routes({k: v["status"] for k, v in e["scores"].items()})
        if chosen[STAGES[-1]] != e["source"]:
            raise ValueError("Final route does not reconstruct the issued forecast")
        series.append((e, chosen))
    results = []
    for previous, enabled in zip((STAGES[0], *STAGES[:-1]), STAGES, strict=True):
        counts = Counter()
        paired = []
        affected = []
        grouped = defaultdict(list)
        for e, chosen in series:
            src, dest = chosen[previous], chosen[enabled]
            counts[dest] += 1
            a, b = (e["scores"][i]["nmse"] for i in (src, dest))
            if a is not None and b is not None:
                paired.append(b - a)
                if src != dest:
                    affected.append((a, b))
            if b is not None:
                grouped[e["packet"]].append(b)
        group_means = [fmean(s) for s in grouped.values()]
        scored = [x for group in grouped.values() for x in group]
        changed = sum(c[previous] != c[enabled] for _, c in series)
        results.append(
            {
                "enabled": enabled,
                "requests": len(events),
                "scored": len(scored),
                "mean": fmean(scored) if scored else None,
                "mean_by_packet": fmean(group_means) if group_means else None,
                "packets_scored": len(group_means),
                "sources": dict(counts),
                "changed": changed,
                "paired_changes": len(affected),
                "better": sum(a > b for a, b in affected),
                "worse": sum(a < b for a, b in affected),
                "tied": sum(a == b for a, b in affected),
                "before_changed": fmean(a for a, _ in affected) if affected else None,
                "after_changed": fmean(b for _, b in affected) if affected else None,
                "delta": fmean(paired) if paired else None,
                "paired": len(paired),
            }
        )
    return results
