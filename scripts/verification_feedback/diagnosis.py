"""Summaries for one parent, independent of the other intervention cohorts."""

from __future__ import annotations

from collections import Counter

from scripts.flow_verifier import public
from scripts.formal_evaluation import identity as ids

from . import choices, decisions, priority


def structure(v: dict) -> str:
    return v["option"]["key"]


def assessed(v: dict) -> bool:
    return bool(v["assessment"] and v["change"]["protected"])


def passes(v: dict) -> bool:
    return assessed(v) and v["assessment"]["grade"] == "supported"


def cheapest(hits: dict) -> str | None:
    """Diagnostic minimum among protective repairs only, never a deployment rule."""
    return min(
        hits, key=lambda k: (hits[k]["loss"], tuple(hits[k]["cost"]), k), default=None
    )


def summarize(origin: dict, pool: dict, records: dict) -> dict:
    """Parent-local success, the original global band, and the updated one differ."""
    limit = decisions.ceiling(origin["loss"])
    fixed = min(r["loss"] for r in pool.values())
    admissions = choices.protected(records)
    new = min([fixed] + [r["loss"] for r in admissions.values()])
    passed = {k: v for k, v in admissions.items() if v["grade"] == "supported"}
    best = cheapest(passed)
    loss = passed[best]["loss"] if best else None
    competitive = loss is not None and loss <= limit
    s1 = set(sorted(records)[: 2 * priority.WIDTH])
    first = cheapest({k: r for k, r in passed.items() if k in s1})
    return {
        "loss_before": origin["loss"],
        "parent_ceiling": limit,
        "old_minimum": fixed,
        "union_minimum": new,
        "best_slot": best,
        "best_loss": loss,
        "best_first": passed[first]["loss"] if first else None,
        "pass": bool(best),
        "competitive": competitive,
        "first_competitive": bool(first and passed[first]["loss"] <= limit),
        "fixed_band": loss is not None and loss <= decisions.ceiling(fixed),
        "updated_band": loss is not None and loss <= decisions.ceiling(new),
        "newly_passed": any(
            v["change"]["passed"] for v in records.values() if assessed(v)
        ),
        "softened": any(
            v["change"]["softened"] for v in records.values() if assessed(v)
        ),
        "changed": any(
            v["assessment"]["grade"] == "supported"
            and v["option"]["source"] not in ("refit", "exhausted")
            for v in records.values()
            if assessed(v)
        ),
        "eligible": sum(bool(v["assessment"]) for v in records.values()),
        "admissions": len(admissions),
        "passes": len(passed),
        "distinct_passes": len({structure(records[k]) for k in passed}),
        "competitive_starts": sum(v["loss"] <= limit for v in passed.values()),
        "distinct_graphs": len({structure(v) for v in records.values()}),
        "same_mechanism_control": sum(
            v["option"]["source"] in ("refit", "exhausted") for v in records.values()
        ),
    }


def matched_steps(check: dict) -> set[int]:
    """A reproduced response and proof of its mechanism are separate outcomes."""
    e = check.get("evidence", {})
    return (
        {
            i
            for i, (a, b) in enumerate(
                zip(e.get("expected", []), e.get("fitted", []), strict=True)
            )
            if a and a == b
        }
        if check["kind"] == "opposing_recovery"
        else set()
    )


def finding_changes(origin: dict, records: dict) -> list[dict]:
    """Count the same claims across starts. Count per-parent wins separately."""
    rows = []
    for slot, v in sorted(records.items()):
        if not v["assessment"]:
            continue
        target = v["assessment"]
        comparable = zip(origin["checks"], target["checks"], strict=True)
        for i, (a, b) in enumerate(comparable):
            if decisions.identity(a) != decisions.identity(b):
                raise ValueError("Different obligation")
            left, right = matched_steps(a), matched_steps(b)
            rows.append(
                {
                    "slot": slot,
                    "finding": i,
                    **{k: a.get(k) for k in ("citation", *decisions.LABELS)},
                    "before": a["status"],
                    "after": b["status"],
                    "from_basis": a.get("basis"),
                    "to_basis": b.get("basis"),
                    "protected": assessed(v),
                    "consistent": passes(v),
                    "lost_returns": len(left - right),
                    "added_returns": len(right - left),
                    "refinement": bool(b.get("refinement")),
                    "within_parent_tolerance": target["loss"]
                    <= decisions.ceiling(origin["loss"]),
                }
            )
    return rows


def work(v: dict) -> dict:
    d = v["diagnostic"]
    w = d["work"]
    return {
        "calls": d["calls"],
        "window": w.get("window", {}).get("calls", 0),
        "whole": w["whole"]["calls"],
        "unstable": sum(r["unstable"] for r in w.values()),
        "audit_integrations": d["audit_integrations"],
        "endpoints_checked": len(d["trials"]),
        "at_cap": d["calls"] == d["budget"],
        "termination": w["whole"]["termination"],
    }


def trial_rows(p: dict, name: str, records: dict, control: dict) -> list[dict]:
    """Include failures. Repeated structures and repeated numerical calls differ."""
    original = p["rows"][name]
    band = decisions.ceiling(original["loss"])
    known = set(p["keys"].values())
    initial = {ids.content_hash(f) for f in p["fits"].values()}
    static_graph = {structure(v) for v in control.values()}
    static_run = {v["stamp"] for v in control.values()}
    out = []
    for i, (s, v) in enumerate(sorted(records.items())):
        q = v["option"]
        r = v["assessment"]
        change = v["change"]
        c = q["cost"]
        out.append(
            {
                "slot": s,
                "wave": 1 + i // (2 * priority.WIDTH),
                "graph": structure(v),
                "operator": q["family"],
                "kind": q["source"],
                "via": q["parent"],
                "start": q["start"],
                "receipt": v["receipt"],
                "recipe": v["stamp"],
                "prior_graph": structure(v) in known,
                "same_root": structure(v) == p["keys"][name],
                "prior_vector": bool(
                    r and ids.content_hash(public.fitted(v)) in initial
                ),
                "in_static_graphs": structure(v) in static_graph,
                "in_static_calls": v["stamp"] in static_run,
                "eligible": bool(r),
                "issues": " | ".join(v["result"]["issues"]),
                "grade": r["grade"] if r else None,
                "coarse": r["original_grade"] if r else None,
                "loss": r["loss"] if r else None,
                "hidden": c[0],
                "processes": c[1],
                "complexity": c[2],
                "parameters": len(v["result"].get("theta") or []) if r else None,
                "protected": assessed(v),
                "passes": passes(v),
                "competitive": passes(v) and r["loss"] <= band,
                "passed_checks": len(change["passed"]) if r else None,
                "softened_checks": len(change["softened"]) if r else None,
                "lost_checks": len(change["lost"]) if r else None,
                "new_conflicts": len(change["new_conflicts"]) if r else None,
                **work(v),
            }
        )
    return out


def overlap(left: dict, right: dict) -> dict:
    """Intersections are counted within a subject, never across unrelated tasks."""
    a = [v for _, v in sorted(left.items())]
    b = [v for _, v in sorted(right.items())]
    size = 2 * priority.WIDTH

    def pairs(seq):
        return Counter(structure(v) for v in seq[::2])

    def recipes(seq):
        return Counter(v["stamp"] for v in seq)

    return {
        "graphs_common": sum((pairs(a) & pairs(b)).values()),
        "first_common": sum((pairs(a[:size]) & pairs(b[:size])).values()),
        "first_in_all": sum((pairs(a[:size]) & pairs(b)).values()),
        "common_starts": sum((recipes(a) & recipes(b)).values()),
    }


def report_hit(group: dict, records: dict, control: dict, p: dict, second: dict):
    label = group["best_slot"]
    extras = second["extra_screen"] or {}
    hit = records[label] if label else None
    q = hit["option"] if hit else {}
    old = set(p["keys"].values())
    return {
        **group,
        "best_family": q.get("family"),
        "best_source": q.get("source"),
        "best_via": q.get("parent"),
        "best_old_graph": q["key"] in old if hit else None,
        "best_in_static": hit["stamp"] in {v["stamp"] for v in control.values()}
        if hit
        else None,
        "best_step": int(label.split("-")[1]) + 1 if hit else None,
        "branch": second["branch"],
        "adapted": second.get("adapt"),
        "extra_options": extras.get("size", 0),
        "extra_emitted": extras.get("counts", {}).get("emitted", 0),
        **overlap(records, control),
    }
