"""Paired analysis with the equation as the resampling and reporting unit."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from statistics import fmean

import numpy as np

from . import fit, menus, panel

N_BOOT = 10000
SEED = 6122192
PRIMARY = ("wide", *menus.METHODS)


def paired_indices(groups: list[str]) -> np.ndarray:
    """Sample whole equations with replacement within each prespecified group."""
    rng = np.random.default_rng(SEED)
    ids = np.asarray(groups)
    return np.column_stack(
        [
            rng.choice(indices, (N_BOOT, len(indices)))
            for key in sorted(set(groups))
            if (indices := np.flatnonzero(ids == key)).size
        ]
    )


def counts(left: np.ndarray, right: np.ndarray, practical: bool) -> list[int]:
    if (
        left.shape != right.shape
        or not np.isfinite([left, right]).all()
        or min(left.min(), right.min()) < 0
    ):
        raise ValueError("Expected paired nonnegative scores")
    threshold = (
        np.maximum(1e-4, 0.05 * np.minimum(left, right)) if practical else fit.MARGIN
    )
    diff = left - right
    return [
        int(np.sum(rule))
        for rule in (diff < -threshold, abs(diff) <= threshold, diff > threshold)
    ]


def interval(vals: np.ndarray, ids: np.ndarray) -> list[float]:
    return np.percentile(vals[ids].mean(axis=1), [2.5, 97.5]).tolist()


def difference(left: np.ndarray, right: np.ndarray, ids: np.ndarray) -> dict:
    delta = left - right
    without = (delta.sum() - delta) / (len(delta) - 1) if len(delta) > 1 else delta
    return {
        "difference": float(delta.mean()),
        "interval": interval(delta, ids),
        "median_difference": float(np.median(delta)),
        "omission_range": [float(without.min()), float(without.max())],
        "numerical": counts(left, right, False),
        "practical": counts(left, right, True),
        "most_helpful_index": int(np.argmin(delta)),
        "least_helpful_index": int(np.argmax(delta)),
    }


def _summary(rows: dict, groups: list[str]) -> dict:
    ids = paired_indices(groups)
    cases = list(rows.values())
    series = [list(r["draws"].values()) for r in cases]
    table = series[0][0]["scores"]
    error, summary = {}, {}
    for name in table:

        def values(metric, arm=name):
            return np.array(
                [[d["scores"][arm][metric] for d in draws] for draws in series]
            )

        fresh = values("fresh")
        x = fresh.mean(axis=1)
        error[name] = x
        summary[name] = {
            "training": float(values("training").mean()),
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "interval": interval(x, ids),
            "mean_seed_range": float(np.mean(np.ptp(fresh, axis=1))),
            "median_rate_error": float(
                np.median(values("effect_relative_error").mean(axis=1))
            ),
            "rates_within_5pct": int(np.sum(values("effect_relative_error") <= 0.05)),
            "selected_match": int(values("selected_match").sum()),
        }
    pairs = [
        ("combined", "deterministic"),
        ("combined", "20b"),
        ("20b", "deterministic"),
        *((k, "wide") for k in menus.METHODS),
        *((k + "_pooled", k) for k in menus.METHODS),
        *(
            (a + suffix, b + suffix)
            for suffix in ("_pooled", "_pure")
            for a, b in combinations(menus.METHODS, 2)
        ),
        *(
            (k, f"deterministic_{m}")
            for m in menus.BUDGETS[1:]
            for k in ("20b", "combined")
            if f"deterministic_{m}" in table
        ),
    ]
    if "deterministic_time" in table:
        pairs.extend(("deterministic_time", k) for k in PRIMARY)
    comparisons = {}
    for x, y in pairs:
        row = difference(error[x], error[y], ids)
        for key in ("most_helpful", "least_helpful"):
            row[key] = list(rows)[row.pop(key + "_index")]
        comparisons[x + " vs " + y] = row
    return {
        "n": len(cases),
        "draws": sum(map(len, series)),
        "methods": summary,
        "comparisons": comparisons,
    }


def _coverage(events: list[dict], arm: str) -> dict:
    resources = [e["allocation"][arm] for e in events]
    if (
        {r["supports"] for r in resources} != {34107}
        or {r["pooled_supports"] for r in resources} != {36051}
        or any(len(r["offers"]) != 12 for r in resources)
    ):
        raise ValueError("Unequal budgets")
    included = Counter(t["source"] for r in resources for t in r["offers"])
    used = Counter(
        src for e in events for src in {t["source"] for t in e["scores"][arm]["terms"]}
    )
    loss = np.array([e["scores"][arm]["fresh"] for e in events])
    alternate = np.array([e["scores"][arm + "_unchosen"]["fresh"] for e in events])
    gaps = np.array(
        [r["training_by_block"][0] - r["training_by_block"][1] for r in resources]
    )
    return {
        "offers": dict(included),
        "using": dict(used),
        "offered_match": sum(r["offered_match"] for r in resources),
        "selected_match": sum(e["scores"][arm]["selected_match"] for e in events),
        "reserve_used": sum(
            any(t["source"] == "reserve" for t in r["offers"]) for r in resources
        ),
        "first": int(np.sum(gaps < -fit.MARGIN)),
        "tie": int(np.sum(abs(gaps) <= fit.MARGIN)),
        "second": int(np.sum(gaps > fit.MARGIN)),
        "against_unchosen": counts(loss, alternate, False),
        "practical_against_unchosen": counts(loss, alternate, True),
        "mean_training_selection_regret": float(np.maximum(0, loss - alternate).mean()),
        "mean_unselected_error": float(alternate.mean()),
    }


def analyze(data: dict, calls: dict) -> dict:
    """Equally weight equations. The repeated 20B draws belong to the same equation."""
    series = list(data.values())
    events = [r for v in series for r in v["draws"].values()]
    if len({len(row["draws"]) for row in series}) != 1 or len(events) != calls["calls"]:
        raise ValueError("Incomplete draw panel")
    groups = [v["law"]["group"] for v in series]
    if set(groups) - set(panel.GROUPS):
        raise ValueError("Unexpected class")
    summary = {"all": _summary(data, groups)}
    for group in dict.fromkeys(groups):
        rows = {k: v for k, v in data.items() if v["law"]["group"] == group}
        summary[group] = _summary(rows, [group] * len(rows))
    coverage = {arm: _coverage(events, arm) for arm in menus.METHODS}
    durations = [
        v["response"]["seconds"] for v in events if v["response"]["seconds"] is not None
    ]
    quotes = [e["allowance"] for e in events if e["allowance"] is not None]
    timed = {}
    if quotes:
        if len(quotes) != len(events) or any(q["used"] > q["credit"] for q in quotes):
            raise ValueError("Incomplete or excessive inference-time allowance")
        timed = {
            "mean_blocks": fmean(q["blocks"] for q in quotes),
            "mean_supports": fmean(q["subsets"] for q in quotes),
            "at_cap": sum(q["cap"] for q in quotes),
            "mean_spent": fmean(q["used"] for q in quotes),
            "mean_unspent": fmean(q["credit"] - q["used"] for q in quotes),
            "additional_selection": sum(q["index"] >= 2 for q in quotes),
        }
    return {
        "timing": timed,
        "results": summary,
        "coverage": coverage,
        "calls": calls
        | {
            "seconds": sum(durations),
            "mean_seconds": fmean(durations) if durations else None,
            "median_seconds": float(np.median(durations)) if durations else None,
        },
        "proposed_match": {
            "deterministic": sum(v["deterministic_proposed_match"] for v in series),
            "20b": sum(e["20b_proposed_match"] for e in events),
            "20b_any_seed": sum(
                any(d["20b_proposed_match"] for d in v["draws"].values())
                for v in series
            ),
        },
    }
