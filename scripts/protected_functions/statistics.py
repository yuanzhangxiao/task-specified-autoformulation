"""Paired post-release contrasts, with intact family resampling and all repetitions."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import mean, median

import numpy as np

from scripts.scratch_transfer import registry
from scripts.scratch_transfer import statistics as earlier

from . import arms

SIMPLE = ("algorithm", "algorithm_library")
HYBRID = ("frozen", "library", "successor", *arms.ADDITIONAL)
PAIRS = (
    ("protected", "library"),
    ("protected", "reserve"),
    ("wide_llm", "protected"),
    ("wide_llm", "wide_library"),
    ("protected", "successor"),
    ("routed", "restart"),
    ("routed", "wide_llm"),
    ("library", "frozen"),
    ("successor", "frozen"),
    ("successor", "library"),
    ("wide_library", "reserve"),
)


def labels(arm: str) -> tuple[str, ...]:
    if arm in SIMPLE:
        return (arm,)
    if arm not in HYBRID:
        raise ValueError("Unknown research method")
    return tuple(f"{arm}.s{i}" for i in registry.REPS)


def paired_interval(first: dict, second: dict, families: dict) -> dict:
    """Keep both numerator and denominator paired, including family omission."""
    if (
        set(first) != set(second)
        or set(first) != set(families)
        or len(set(families.values())) < 2
        or any(
            v < 0 or not isfinite(v) for vals in (first, second) for v in vals.values()
        )
    ):
        raise ValueError("Unaligned or invalid scores or family identifiers")
    groups = defaultdict(list)
    for k in sorted(first):
        groups[families[k]].append(k)
    totals = np.array(
        [
            [
                len(group),
                fsum(first[k] - second[k] for k in group),
                fsum(second[k] for k in group),
            ]
            for _, group in sorted(groups.items())
        ]
    )
    draws = np.random.default_rng(30122026).integers(
        len(groups), size=(20_000, len(groups))
    )
    n, diff, base = totals[draws].sum(axis=1).T
    absolute = np.quantile(diff / n, [0.025, 0.975], method="linear").tolist()
    relative = None
    if np.all(base > 0):
        relative = np.quantile(diff / base, [0.025, 0.975], method="linear").tolist()
    leave = {
        name: mean(first[k] - second[k] for k in first if families[k] != name)
        for name in sorted(groups)
    }
    return {
        "absolute": absolute,
        "relative": relative,
        "valid": int(np.count_nonzero(base > 0)),
        "within_one_percent": bool(
            relative and relative[0] >= -0.01 and relative[1] <= 0.01
        ),
        "leave_out": leave,
        "leave_range": [min(leave.values()), max(leave.values())],
    }


def values(cases: dict, arm: str, metric: str = "nmse", rep: int | None = None) -> dict:
    """A repetition mean of errors within each system. Never average curves."""
    tags = labels(arm)
    if rep is not None and len(tags) > 1:
        tags = (tags[rep],)
    return {
        k: mean(
            v[t]["nmse"] if metric == "nmse" else v[t]["effects"][metric]["nmse"]
            for t in tags
        )
        for k, v in cases.items()
    }


def summary(cases: dict, arm: str) -> dict:
    scores = values(cases, arm)
    events = [
        e
        for v in cases.values()
        for tag in labels(arm)
        for e in v[tag]["events"].values()
    ]
    return {
        "mean": mean(scores.values()),
        "median": median(scores.values()),
        "worst": max(scores.values()),
        "events": len(events),
        "supported": sum(e["supported"] for e in events),
        "fallback": sum(e["fallback"] for e in events),
        "effects": {m: mean(values(cases, arm, m).values()) for m in earlier.CONTRASTS},
        "rep_means": [
            mean(values(cases, arm, rep=i).values()) for i in range(len(labels(arm)))
        ],
        "systems": scores,
    }


def _coverage(cases: dict, a: str, b: str):
    transitions = Counter()
    for v in cases.values():
        for i, j in zip(labels(a), labels(b), strict=True):
            earlier_events = v[j]["events"]
            later = v[i]["events"]
            if set(earlier_events) != set(later):
                raise ValueError("Changed event coverage")
            for k, w in earlier_events.items():
                for field in ("supported", "fallback"):
                    if later[k][field] != w[field]:
                        transitions[
                            field + ("_gained" if later[k][field] else "_lost")
                        ] += 1
    return dict(transitions)


def contrast(cases: dict, families: dict, a: str, b: str, metric: str = "nmse") -> dict:
    x = values(cases, a, metric)
    y = values(cases, b, metric)
    by_key = {k: earlier.comparison(x[k], y[k]) for k in x}
    delta = mean(z["delta"] for z in by_key.values())
    base = mean(y.values())
    by_rep = []
    repeats = Counter()
    for i, j in zip(labels(a), labels(b), strict=True):
        changes = []
        for d in cases.values():
            if metric == "nmse":
                left, right = d[i]["nmse"], d[j]["nmse"]
            else:
                left, right = (
                    d[i]["effects"][metric]["nmse"],
                    d[j]["effects"][metric]["nmse"],
                )
            entry = earlier.comparison(left, right)
            repeats[entry["outcome"]] += 1
            changes.append(entry["delta"])
        by_rep.append(mean(changes))
    return {
        "left": a,
        "right": b,
        "delta": delta,
        "relative": delta / base if base else None,
        "median_delta": median(v["delta"] for v in by_key.values()),
        "cases": by_key,
        "by_repetition": by_rep,
        "repeat_counts": dict(repeats),
        "counts": dict(Counter(r["outcome"] for r in by_key.values())),
        "material": dict(Counter(r["material"] for r in by_key.values())),
        "interval": paired_interval(x, y, families),
        "coverage": _coverage(cases, a, b),
    }


def summarize(cases: dict, families: dict) -> dict:
    """Report every registered comparison, even if no decisions changed."""
    if set(cases) != set(families) or any(
        set(row) != {k for m in (*SIMPLE, *HYBRID) for k in labels(m)}
        for row in cases.values()
    ):
        raise ValueError("Incomplete roster")
    return {
        "arms": {k: summary(cases, k) for k in (*SIMPLE, *HYBRID)},
        "comparisons": {f"{a}-{b}": contrast(cases, families, a, b) for a, b in PAIRS},
        "effects": {
            s: {f"{a}-{b}": contrast(cases, families, a, b, s) for a, b in PAIRS}
            for s in earlier.CONTRASTS
        },
    }
