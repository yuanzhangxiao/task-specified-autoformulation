"""Summaries over decisions, then equations, paired by independent schedule blocks."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

import numpy as np

from . import assessment, panel, policies

SHUFFLED = "shuffled"
METHODS = (*tuple(m for m in assessment.METHODS if m not in policies.NULLS), SHUFFLED)
PAIRS = (
    ("lm_shape", "lm_fixed"),
    ("lm_shape", "lm_random"),
    ("lm_shape", SHUFFLED),
    ("lm_shape", "preset_shape"),
    ("lm_shape", "library_shape"),
    ("preset_shape", "preset_fixed"),
    ("combined", "preset_shape"),
    ("library_combined", "library_shape"),
    ("library_shape", "preset_shape"),
    ("combined", "lm_shape"),
    ("library_shape", "starting"),
    ("lm_shape", "starting"),
)


def outcome(a: float, b: float) -> int:
    """Return -1 for a practical reduction, 0 for near tie and +1 for increase."""
    if not np.isfinite([a, b]).all() or min(a, b) < 0:
        raise ValueError("Expected two finite nonnegative losses")
    return 0 if abs(a - b) <= max(1e-4, 0.05 * min(a, b)) else (-1 if a < b else 1)


def pairing(pairs: list[tuple[int, float, float]]) -> dict:
    """Resample complete generating blocks after averaging over calls per law."""
    if not pairs:
        return {"n": 0}
    labels = sorted({k for k, _, _ in pairs})
    by_block = np.array([sum(a - b for k, a, b in pairs if k == j) for j in labels])
    counts = np.array([sum(1 for k, _, _ in pairs if k == j) for j in labels])
    rng = np.random.default_rng(421721)
    pick = rng.integers(len(labels), size=(10000, len(labels)))
    boot = by_block[pick].sum(axis=1) / counts[pick].sum(axis=1)
    counts = Counter(outcome(a, b) for _, a, b in pairs)
    return {
        "n": len(pairs),
        "blocks": len(labels),
        "mean_difference": fmean(a - b for _, a, b in pairs),
        "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
        "wins": counts[-1],
        "ties": counts[0],
        "losses": counts[1],
    }


def score_rows(entry: dict, method: str) -> list[dict]:
    methods = policies.NULLS if method == SHUFFLED else (method,)
    return [
        v["scores"][k] for v in entry["evaluation"]["draws"].values() for k in methods
    ]


def cost(entry: dict, draw: str, method: str) -> dict:
    """Count full standalone charges, also when an identical fit is cached."""
    book = entry["plan"]["assignment"]
    database = book["rankings"]
    menu = book["draws"][draw][method]
    result = entry["fits"]["draws"][draw][method]
    sources = {item["proposal"] for item in menu}
    if method.startswith("library"):
        sources.update(policies.LIBRARY)
    rank = 0.0
    probes = 0
    if method not in ("lm_random", "lm_fixed", "preset_fixed"):
        rank = book["bank_seconds"] + sum(database[op]["seconds"] for op in sources)
        probes = sum(t["probes"] for op in sources for t in database[op]["ranking"])
    return {
        "screen_seconds": rank,
        "probe_count": probes,
        "profile_seconds": result["profile_seconds"],
        "joint_seconds": result["joint_seconds"],
        **{k: result[k] for k in ("slots", "used", "fitted", "evaluations", "subsets")},
    }


def case_stats(entry: dict) -> dict:
    controls = entry["evaluation"]
    diagnostic = controls["reference"]["screen"]
    means = {}
    for m in METHODS:
        values = score_rows(entry, m)
        finite = [v["nmse"] for v in values if v["status"] == "ok"]
        means[m] = fmean(finite) if len(finite) == len(values) else None
    return {
        "block": controls["law"]["block"],
        "group": controls["law"]["group"],
        "op": diagnostic["operation"],
        "rank": diagnostic["rank"],
        "expected": diagnostic["expected"],
        "predicted": diagnostic["table"][0]["template"],
        "named": sum(r["named"] > 0 for r in controls["draws"].values()),
        "means": means,
    }


def summarize_group(records: dict, cases: dict) -> dict:
    rows = list(cases.values())
    methods = {}
    for m in METHODS:
        scores = [v for k in cases for v in score_rows(records[k], m)]
        finite = [r["means"][m] for r in rows if r["means"][m] is not None]
        methods[m] = {
            "mean": fmean(finite) if len(finite) == len(cases) else None,
            "complete_case_mean": fmean(finite) if finite else None,
            "median": float(np.median(finite)) if finite else None,
            "cases": len(finite),
            "decisions": len(scores),
            "failed": sum(s["status"] != "ok" for s in scores),
            "recovered": sum(
                s.get("relative_rate") is not None and s["relative_rate"] < 1e-5
                for s in scores
            ),
        }
    diffs = {}
    for method, control in PAIRS:
        pairs = [
            (r["block"], r["means"][method], r["means"][control])
            for r in rows
            if r["means"][method] is not None and r["means"][control] is not None
        ]
        diffs[method + "-" + control] = pairing(pairs)
    ranks = [r["rank"] for r in rows if r["rank"] is not None]
    return {
        "cases": len(rows),
        "methods": methods,
        "comparisons": diffs,
        "available": len(ranks),
        "first": ranks.count(1),
        "top_two": sum(k <= 2 for k in ranks),
        "identical_operation_packets": sum(r["named"] for r in rows),
    }


def totals(records: dict) -> dict:
    """Identify missing costs explicitly rather than silently imputing zeros."""
    calls = [v for r in records.values() for v in r["draws"].values()]
    elapsed = [c["seconds"] for c in calls if c["seconds"] is not None]
    usage = [
        c["usage"]["total_tokens"]
        for c in calls
        if "total_tokens" in c.get("usage", {})
    ]
    slots = Counter()
    for r in records.values():
        bank = r["plan"]["assignment"]
        for c in r["draws"].values():
            for op in policies.as_three(c["forms"]):
                slots[bank["rankings"][op]["status"] if op else "absent"] += 1
    costs = {}
    for m in policies.POLICIES:
        values = [cost(r, j, m) for r in records.values() for j in r["draws"]]
        costs[m] = {k: fmean(t[k] for t in values) for k in values[0]}
    cache = [v["fit"] for r in records.values() for v in r["fits"]["cache"].values()]
    return {
        "requests": len(calls),
        "statuses": dict(Counter(c["status"] for c in calls)),
        "tokens": sum(usage),
        "unknown_tokens": len(calls) - len(usage),
        "known_seconds": sum(elapsed),
        "unknown_seconds": len(calls) - len(elapsed),
        "mean_seconds": fmean(elapsed) if elapsed else None,
        "operation_slots": dict(slots),
        "unique_profile_status": dict(Counter(t["status"] for t in cache)),
        "arm_means": costs,
    }


def summarize(records: dict) -> dict:
    cases = {k: case_stats(r) for k, r in records.items()}
    coverage = {}
    for name, ops in (
        ("preset", set(policies.PRESET)),
        ("additional", set(policies.LIBRARY) - set(policies.PRESET)),
        ("outside", set(panel.OPERATIONS) - set(policies.LIBRARY)),
    ):
        example = {
            k: c for k, c in cases.items() if c["op"] in ops and c["rank"] is not None
        }
        if example:
            coverage[name] = summarize_group(records, example)
    nested = {k: c for k, c in cases.items() if c["rank"] is None}
    if nested:
        coverage["missing_argument"] = summarize_group(records, nested)
    all_scores = [
        v
        for row in records.values()
        for draw in row["evaluation"]["draws"].values()
        for v in draw["scores"].values()
        if v["status"] == "ok"
    ]
    return {
        "cases": cases,
        "totals": totals(records),
        "all": summarize_group(records, cases),
        "by_argument": {
            g: summarize_group(
                records, {k: c for k, c in cases.items() if c["group"] == g}
            )
            for g in sorted({v["group"] for v in cases.values()})
        },
        "by_coverage": coverage,
        "max_grid_delta": max(v["max_grid_delta"] for v in all_scores),
        "max_nmse_delta": max(abs(v["nmse"] - v["refined_nmse"]) for v in all_scores),
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from autoformalism.rebuttal.prefit_replay import sealed_write

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    index, rows = assessment.load(args.root)
    result = summarize(rows)
    sealed_write(
        args.root / "scores.json", {"plan": index["artifact_sha256"], "value": result}
    )
    print(json.dumps(result["all"], indent=2))
