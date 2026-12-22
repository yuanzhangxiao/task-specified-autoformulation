"""Descriptive analyses with no effect on fitting, selection or test access."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from . import competition, metrics, policies


def equivalent_outer(forms: list[str], truth: str) -> bool:
    """Count only exact trees after dropping redundant exterior factors."""
    for text in forms:
        try:
            if competition.core(text) == competition.core(truth):
                return True
        except ValueError:
            continue
    return False


def _difference(cases: dict, keys: list[str]) -> dict:
    a, b = "lm_shape", "lm_fixed"
    pairs = [
        (cases[k]["block"], cases[k]["means"][a], cases[k]["means"][b]) for k in keys
    ]
    paired = metrics.pairing(pairs)
    if not pairs:
        return paired
    return paired | {a: fmean(u for _, u, v in pairs), b: fmean(v for _, u, v in pairs)}


def additional(cases: dict, items: dict, extra: dict) -> dict:
    """Inspect missing calls, operation supply and sensitivity to single cases."""
    missing = [
        (k, j)
        for k, item in items.items()
        for j, d in item["draws"].items()
        if d["status"] != "valid"
    ]
    affected = {cases[k]["block"] for k, _ in missing}
    skip = [k for k, v in cases.items() if v["block"] not in affected]
    status = Counter()
    named = Counter()
    used = Counter()
    for k, item in items.items():
        c = cases[k]
        for d in item["draws"].values():
            same = equivalent_outer(d["operations"], c["op"])
            status["same"] += int(same)
            status["same_available"] += int(same and c["rank"] is not None)
            err = d["scores"]["lm_shape"].get("relative_rate")
            status["match_and_recovered"] += int(
                same and err is not None and err < 1e-5
            )
            named.update(d["operations"])
            used[
                sum(
                    t["source"] == "expansion" for t in d["models"]["lm_shape"]["terms"]
                )
            ] += 1
    effect = {k: v["library_shape"] - v["compete"] for k, v in extra.items()}
    standout = max(effect, key=effect.get)
    kept = [row for k, row in extra.items() if k != standout]
    return {
        "missed_draws": missing,
        "affected_blocks": sorted(affected),
        "excluding_incomplete_blocks": _difference(cases, skip),
        "operation_matches": dict(status),
        "terms": dict(used),
        "frequencies": named.most_common(),
        "most_improved": standout,
        "without_largest_gain": {
            m: fmean(r[m] for r in kept)
            for m in ("library_shape", "compete", "shuffle")
        },
        "bank_operations": len(policies.LIBRARY),
    }


def paired_public(rows: dict) -> dict:
    a, b = "lm_shape", "lm_fixed"
    cells = [(e["scores"][a]["nmse"], e["scores"][b]["nmse"]) for e in rows.values()]
    margin = [metrics.outcome(x, y) for x, y in cells]
    delta = [x - y for x, y in cells]
    return {
        "strict": [
            sum(d < 0 for d in delta),
            delta.count(0),
            sum(d > 0 for d in delta),
        ],
        "practical": [margin.count(-1), margin.count(0), margin.count(1)],
    }
