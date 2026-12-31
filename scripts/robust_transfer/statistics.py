"""Paired comparisons of complete methods. A repetition is never a new system."""

from __future__ import annotations

from collections import Counter
from math import fsum
from statistics import mean, median

from scripts.protected_functions import statistics as old
from scripts.scratch_transfer import registry
from scripts.scratch_transfer import statistics as metrics

from . import backup

MULTIPLE = (*old.HYBRID, *backup.ARMS)
ALL = (*old.SIMPLE, *MULTIPLE)
PAIRS = (
    "shield-routed",
    "compact-direct",
    "combined-routed",
    "backup-routed",
    "invariant-routed",
    "shield-backup",
    "shield-invariant",
    "direct-polish",
    "compact-polish",
    "polish-routed",
    "direct-routed",
    "compact-routed",
    "combined-compact",
    "combined-shield",
    "combined-frozen",
    "combined-algorithm_library",
    "routed-frozen",
)


def labels(arm: str) -> tuple[str, ...]:
    if arm in old.SIMPLE:
        return (arm,)
    if arm not in MULTIPLE:
        raise ValueError("Unknown arm")
    return tuple(f"{arm}.s{i}" for i in registry.REPS)


def _score(row, metric):
    if metric == "nmse":
        return row["nmse"]
    return row["effects"][metric]["nmse"]


def values(cases: dict, arm: str, metric: str = "nmse", rep: int | None = None) -> dict:
    names = labels(arm)
    if rep is not None and arm not in old.SIMPLE:
        names = (names[rep],)
    return {
        k: mean(_score(case[s], metric) for s in names) for k, case in cases.items()
    }


def summary(cases: dict, arm: str) -> dict:
    scores = values(cases, arm)
    events = [
        e
        for case in cases.values()
        for tag in labels(arm)
        for e in case[tag]["events"].values()
    ]
    coverage = Counter(e["route"] for e in events)
    totals = {
        route: fsum(e["nmse"] for e in events if e["route"] == route) / len(events)
        for route in sorted(coverage)
    }
    if sum(e["fallback"] for e in events) != len(events) - coverage["primary"]:
        raise ValueError("Incorrect service status")
    return {
        "mean": mean(scores.values()),
        "median": median(scores.values()),
        "worst": max(scores.values()),
        "systems": scores,
        "events": len(events),
        "worst_event": max(e["nmse"] for e in events),
        "effects": {k: mean(values(cases, arm, k).values()) for k in metrics.CONTRASTS},
        "rep_means": [
            mean(values(cases, arm, rep=i).values()) for i in range(len(labels(arm)))
        ],
        "supported": sum(e["supported"] for e in events),
        "fallback": len(events) - coverage["primary"],
        "served": dict(coverage),
        "contributions": totals,
    }


def paired_events(cases: dict, a: str, b: str):
    """Duplicate a single control only to compare paired deployment decisions."""
    left, right = labels(a), labels(b)
    repeats = max(len(left), len(right))
    for k in sorted(cases):
        for r in range(repeats):
            x, y = (
                cases[k][names[r % len(names)]]["events"] for names in (left, right)
            )
            if set(x) != set(y):
                raise ValueError("Different events")
            for s in sorted(x):
                yield k, r, s, x[s], y[s]


def coverage(cases: dict, a: str, b: str) -> dict:
    counts = Counter()
    transition = Counter()
    loss = Counter()
    for _, _, _, x, y in paired_events(cases, a, b):
        counts["pairs"] += 1
        key = y["route"] + "->" + x["route"]
        transition[key] += 1
        loss[key] += x["nmse"] - y["nmse"]
        counts["support_gained"] += int(x["supported"] and not y["supported"])
        counts["support_lost"] += int(y["supported"] and not x["supported"])
    return {
        "counts": dict(counts),
        "transitions": dict(transition),
        "mean_shift_by_transition": {k: v / counts["pairs"] for k, v in loss.items()},
    }


def comparison(
    cases: dict, families: dict, a: str, b: str, metric: str = "nmse"
) -> dict:
    x, y = values(cases, a, metric), values(cases, b, metric)
    effects = {k: metrics.comparison(v, y[k]) for k, v in x.items()}
    n = len(effects)
    diff = mean(v["delta"] for v in effects.values())
    avg = mean(y.values())
    contributions = {
        g: fsum(effects[k]["delta"] for k in effects if families[k] == g) / n
        for g in sorted(set(families.values()))
    }
    return {
        "mean_change": diff,
        "relative": diff / avg if avg else None,
        "median_change": median(v["delta"] for v in effects.values()),
        "outcome": dict(Counter(r["outcome"] for r in effects.values())),
        "material": dict(Counter(r["material"] for r in effects.values())),
        "rep_mean_changes": [
            mean(
                i - j
                for i, j in zip(
                    values(cases, a, metric, r).values(),
                    values(cases, b, metric, r).values(),
                    strict=True,
                )
            )
            for r in range(max(len(labels(a)), len(labels(b))))
        ],
        "systems": effects,
        "family_contribution": contributions,
        "sensitivity": old.paired_interval(x, y, families),
    }


def summarize(cases: dict, families: dict) -> dict:
    if set(cases) != set(families) or any(
        set(case) != {s for name in ALL for s in labels(name)}
        for case in cases.values()
    ):
        raise ValueError("Incomplete analysis roster")
    comparisons = {}
    for pair in PAIRS:
        a, b = pair.split("-")
        comparisons[pair] = {
            "coverage": coverage(cases, a, b),
            **{
                k: comparison(cases, families, a, b, k)
                for k in ("nmse", *metrics.CONTRASTS)
            },
        }
    return {"methods": {a: summary(cases, a) for a in ALL}, "comparisons": comparisons}
