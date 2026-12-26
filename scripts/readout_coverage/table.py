"""Rank realized errors by form while retaining both starts and failed audits."""

from __future__ import annotations

from collections import Counter
from statistics import median

from scripts.process_evidence import loss


def _best(starts: list[dict]) -> dict:
    if len(starts) != 2 or [s["start"] for s in starts] != [0, 1]:
        raise ValueError("Missing or reordered seed")
    good = [s for s in starts if not s["issues"]]
    best = min(good, key=lambda s: (s["nmse"], s["start"]), default=None)
    return {
        "starts": starts,
        "qualified": len(good),
        "best_start": best["start"] if best else None,
        "nmse": best["nmse"] if best else None,
        "rank": None,
    }


def _rank(entries: dict, arm: str) -> dict:
    attempts = [v for f in entries.values() if arm in f for v in f[arm]["starts"]]
    success = [v for v in attempts if not v["issues"]]
    order = sorted(
        (k for k, x in entries.items() if arm in x and x[arm]["qualified"]),
        key=lambda k: (entries[k][arm]["nmse"], entries[k]["invitation"]),
    )
    for rank, k in enumerate(order, 1):
        entries[k][arm]["rank"] = rank

    def describe(k):
        if k is None:
            return None
        e = entries[k]
        return {
            "key": k,
            "readout": e["readout"],
            "invitation": e["invitation"],
            "raw_rank": e["raw_rank"],
            "within_link": e["within_link"],
            "rank": e[arm]["rank"],
            "best": e[arm]["starts"][e[arm]["best_start"]],
        }

    nominee = next((k for k in order if entries[k]["nominees"]), None)
    top = order[0] if order else None
    delta = (
        entries[top][arm]["nmse"] - entries[nominee][arm]["nmse"]
        if nominee is not None
        else None
    )
    return {
        "attempted_forms": len(attempts) // 2,
        "qualified_forms": len(order),
        "both_qualified": sum(entries[k][arm]["qualified"] == 2 for k in order),
        "fits": len(attempts),
        "qualified": len(success),
        "calls": sum(v["calls"] for v in attempts),
        "allowance": loss.LIMIT * len(attempts),
        "audit_integrations": sum(v["audit_integrations"] for v in attempts),
        "cap_reached": sum(v["calls"] == loss.LIMIT for v in attempts),
        "failures": dict(
            Counter(" / ".join(v["issues"]) for v in attempts if v["issues"])
        ),
        "recovery": dict(Counter(v["recovery"] for v in success)),
        "original_parity": sum(v["parity"] is True for v in attempts),
        "best_nominee": describe(nominee),
        "best_returned": describe(top),
        "change_from_nominee": delta,
    }


def _paired(deltas: list[float]) -> dict:
    return {
        "paired": len(deltas),
        "lower": sum(d < -1e-12 for d in deltas),
        "higher": sum(d > 1e-12 for d in deltas),
        "tied": sum(abs(d) <= 1e-12 for d in deltas),
        "median_fixed_minus_free": median(deltas) if deltas else None,
    }


def summarize(screen: dict, nominations: dict, reports: dict) -> dict:
    """Keep the primary selection fixed and leave failed forms unranked."""
    forms = {}
    changes = []
    best_changes = []
    for f in screen["forms"]:
        key = f["key"]
        out = f | {"nominees": nominations.get(key)}
        for arm in ("free", "fixed"):
            if arm == "fixed" and f["restriction"] != "eligible":
                continue
            out[arm] = _best([reports[key, j, arm] for j in range(2)])
        forms[key] = out
        if "fixed" not in out:
            continue
        for a, b in zip(out["free"]["starts"], out["fixed"]["starts"], strict=True):
            if not a["issues"] and not b["issues"]:
                changes.append(b["nmse"] - a["nmse"])
        if out["free"]["qualified"] and out["fixed"]["qualified"]:
            best_changes.append(out["fixed"]["nmse"] - out["free"]["nmse"])
    return {
        "forms": forms,
        "regressions": screen["regressions"],
        "free": _rank(forms, "free"),
        "fixed": _rank(forms, "fixed"),
        "by_start": _paired(changes),
        "by_form": _paired(best_changes),
    }
