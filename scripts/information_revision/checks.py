"""Re-evaluate matched trajectories rather than crediting reachability alone."""

from __future__ import annotations

from scripts.information_revision import resolution
from scripts.information_revision.evidence import Evidence, Pair
from scripts.information_revision.waveforms import Responses
from scripts.integration_audit.training import active, edges
from scripts.robust_transfer import backup
from scripts.robust_transfer.surgery import Seed


def contrast(ev: Evidence, point: dict, pairs: list[Pair]) -> dict | None:
    if not pairs or "model" not in point or point["result"]["issues"]:
        return None
    factor = point["result"].get("factor", 1)
    prediction = resolution.values(ev.t, Seed.parent(point), factor)
    return Responses(ev, pairs).summary(prediction)


def collect(ev: Evidence, point, *, before=None) -> dict:
    """An effective path on the fitted points may have no total contribution."""
    result = ev.bound(point)
    if not point or "model" not in point or point["result"]["issues"] or ev.impossible:
        return result
    old = before if before and "model" in before else point
    pairs = ev.missing(edges(old["model"]))
    whole = contrast(ev, point, ev.pairs)
    focus = contrast(ev, point, pairs) if pairs else None
    dormant = False
    if whole:
        pending = {w.address() for w in ev.missing(active(point["result"]))}
        dormant = any(
            not s["visible"] and w.address() not in pending
            for w, s in zip(ev.pairs, whole["pairs"], strict=True)
        )
    if dormant and result["decision"] == "no_information_edit":
        result = result | {"decision": "review_activation"}
    return result | {
        "silent_despite_path": dormant,
        "prediction_identity": backup.identity(point),
        "whole": whole,
        "focus": focus,
    }


def preservation(ev: Evidence, before: dict, after: dict) -> list[str]:
    """Protect the active topology and actual distinctions on that topology."""
    if not ev.pairs or ev.impossible:
        return []
    prior = active(before["result"])
    current = active(after["result"])
    reasons = []
    if ev.lost(prior, current):
        reasons.append("lost_active_history")
    old = contrast(ev, before, ev.pairs)
    new = contrast(ev, after, ev.pairs)
    if any(
        a["visible"] and not b["visible"]
        for a, b in zip(old["pairs"], new["pairs"], strict=True)
    ):
        reasons.append("lost_empirical_distinction")
    return reasons
