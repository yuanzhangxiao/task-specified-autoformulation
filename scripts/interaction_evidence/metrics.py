"""Paired descriptive comparisons, keeping cases and sample replicates separate."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import fmean, median

from . import forecast, messages, pilot, transfer

TIE = 1e-10
ARMS = (pilot.OLD, *messages.ARMS)


def contrast(left: list[float], right: list[float]) -> dict:
    """Report signed NMSE differences and sensitivity to practical margins."""
    if (
        not left
        or len(left) != len(right)
        or any(not math.isfinite(v) or v < 0 for v in [*left, *right])
    ):
        raise ValueError("Expected finite paired loss measurements")
    delta = [x - y for x, y in zip(left, right, strict=True)]

    def tally(absolute=0, relative=0):
        bands = [max(TIE, absolute, relative * ref) for ref in right]
        lower = sum(x < -b for x, b in zip(delta, bands, strict=True))
        higher = sum(x > b for x, b in zip(delta, bands, strict=True))
        return [lower, len(delta) - lower - higher, higher]

    return {
        "left": fmean(left),
        "right": fmean(right),
        "n": len(delta),
        "delta": fmean(delta),
        "mean_absolute": fmean(map(abs, delta)),
        "relative_mean": fmean(delta) / fmean(right) if fmean(right) > 0 else None,
        "median_absolute": median(map(abs, delta)),
        "max_absolute": max(map(abs, delta)),
        "median": median(delta),
        "counts": tally(),
        "relative_05": tally(relative=0.05),
        "abs_0001": tally(1e-4),
        "abs_0005": tally(5e-4),
        "abs_001": tally(1e-3),
        "differences": delta,
    }


def call_summary(ideas: list[dict]) -> dict:
    """Unactionable, incomplete and valid family slots all count in the budget."""
    usage = [(v["provider"].get("usage") or {}) for v in ideas]
    return {
        "calls": len(ideas),
        "usable": sum(bool(v["forms"]) for v in ideas),
        "valid_slots": sum(len(v["forms"]) for v in ideas),
        "provider": dict(Counter(v["provider"]["status"] for v in ideas)),
        "slot_status": dict(Counter(s for v in ideas for s in v["slots"].values())),
        "unknown_usage": sum(not v for v in usage),
        "prompt_tokens": sum(v.get("prompt_tokens", 0) for v in usage),
        "completion_tokens": sum(v.get("completion_tokens", 0) for v in usage),
    }


def summarize_scalar(records: list[dict]) -> dict:
    """One vote per published variant, then equal weight per distinct data panel."""
    table = {}
    for k in records[0]["arms"]:
        rows = [row["arms"][k] for row in records]
        groups = defaultdict(list)
        for row, item in zip(records, rows, strict=True):
            groups[row["panel"]].append(item["nmse"])
        table[k] = {
            "mean": fmean(r["nmse"] for r in rows),
            "panels": len(groups),
            "grouped_mean": fmean(fmean(v) for v in groups.values()),
            "mean16": fmean(r["nmse16"] for r in rows),
            "novel": sum(
                any(
                    t["class"] == "distinct"
                    for t in v.get("novelty", {}).get("terms", [])
                )
                for v in rows
            ),
            "new_offered": sum(
                v.get("novelty", {}).get("counts", {}).get("distinct", 0) > 0
                for v in rows
            ),
            **{
                s: sum(r[s] for r in rows)
                for s in ("calls", "solves", "masked_replays", "screened")
            },
        }
    pairs = [
        (tag + "_" + policy, ref)
        for tag in ARMS
        for policy, ref in (("proposed", "three_shapes"), ("combined", "wide"))
    ]
    pairs.extend(
        (tag + "_" + policy, prior + "_" + policy)
        for tag, prior in [
            ("surface", "catalog"),
            ("surface", "scores"),
            ("scores", "catalog"),
            ("surface", pilot.OLD),
            ("catalog", pilot.OLD),
        ]
        for policy in ("combined", "proposed")
    )
    contrasts = {}
    for first, second in pairs:
        check = []
        for field in ("nmse", "nmse16"):
            x, y = ([r["arms"][k][field] for r in records] for k in (first, second))
            check.append(contrast(x, y))
        reversals = sum(
            x * y < 0 and min(abs(x), abs(y)) > TIE
            for x, y in zip(
                check[0]["differences"], check[1]["differences"], strict=True
            )
        )
        contrasts[first + "/" + second] = check[0] | {
            "reversals": reversals,
            "fine_delta": check[1]["delta"],
        }
    return {"methods": table, "contrasts": contrasts}


def summarize_transfer(cases: list[dict], method: str) -> dict:
    """Give each equation equal weight regardless of the number of seed draws."""
    if (
        method not in forecast.METHODS
        or [v["case"] for v in cases] != list(range(transfer.N))
        or any(
            [r["round"] for r in v["rows"]] != list(range(len(transfer.SHIFTS)))
            for v in cases
        )
    ):
        raise ValueError("Incomplete independent schedule comparison")
    rows = [r for c in cases for r in c["rows"]]
    by_arm = {}
    for k in rows[0]["arms"]:
        values = [[r["arms"][k][method]["fresh"] for r in c["rows"]] for c in cases]
        scores = [fmean(group) for group in values]
        by_arm[k] = {
            "cases": scores,
            "mean": fmean(scores),
            "median": median(scores),
            "training": fmean(r["arms"][k][method]["training"] for r in rows),
            "supports": sum(r["arms"][k]["supports"] for r in rows),
            "by_draw": values,
        }
    pairs = [
        ("surface_combined", "catalog_combined"),
        ("surface_proposed", "catalog_proposed"),
        ("surface_combined", "reassigned_combined"),
        ("surface_proposed", "reassigned_proposed"),
    ]
    for choice in ("surface", "catalog", "reassigned"):
        pairs.extend(
            [
                (choice + "_combined", "wide"),
                (choice + "_proposed", "three_shapes"),
                (choice + "_proposed", choice + "_arity"),
            ]
        )
    contrasts = {}
    for first, second in pairs:
        x, y = by_arm[first], by_arm[second]
        trials = [
            [a - b for a, b in zip(r, s, strict=True)]
            for r, s in zip(x["by_draw"], y["by_draw"], strict=True)
        ]
        means = [fmean(items) for items in trials]
        omit = [fmean(means[:i] + means[i + 1 :]) for i in range(len(means))]
        contrasts[first + "/" + second] = contrast(x["cases"], y["cases"]) | {
            "per_round": [fmean(t) for t in zip(*trials, strict=True)],
            "all_rounds_better": sum(max(t) < -TIE for t in trials),
            "all_rounds_worse": sum(min(t) > TIE for t in trials),
            "omit_one_range": [min(omit), max(omit)],
        }
    hits = {}
    for label in ("catalog", "surface", "reassigned"):
        matches = [
            [r["ideas"][label]["match"]["match"] for r in c["rows"]] for c in cases
        ]
        hits[label] = {
            "draws": sum(sum(v) for v in matches),
            "laws": sum(any(v) for v in matches),
            "per_law": [sum(v) for v in matches],
        }
    return {
        "methods": by_arm,
        "contrasts": contrasts,
        "hits": hits,
        "worst_oracle": max(c["oracle"]["fresh"] for c in cases),
    }
