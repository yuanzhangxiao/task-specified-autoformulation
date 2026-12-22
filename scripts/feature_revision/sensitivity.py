"""Describe marginal cost and threshold sensitivity without choosing a new fit."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read

from . import features, select


def size(test: dict) -> float:
    """One unit is the original allowed absolute error or factor-of-two band."""
    p, o = test["predicted"], test["observed"]
    if p is None:
        return math.inf
    if "tolerance" in test:
        return abs(p - o) / test["tolerance"]
    if o <= 0:
        raise ValueError("Expected a positive excursion")
    return abs(math.log2(p / o)) if p > 0 else math.inf


def distances(report: dict):
    """Distance to agreement with each measured feature on the evaluation grid."""
    by_id = {(r["row"], r["output"]): r["tests"] for r in report["shapes"]}
    result = {}
    for i, j, kind, errors in features._groups(report):
        tests = by_id[i, j]
        score = max(size(tests[k]) for k in features.KINDS[kind])
        if (score <= 1) != (not errors) and not math.isclose(score, 1, abs_tol=1e-12):
            raise ValueError("Inconsistent normalized tolerance")
        result[i, j, kind] = score
    return result


def margins(before, after, factors=(0.8, 0.9, 1.0, 1.1, 1.2)):
    """Count transitions at fixed detector outputs without fitting at new thresholds."""
    a, b = distances(before), distances(after)
    if a.keys() != b.keys():
        raise ValueError("Different identifiable features")
    result = {}
    for factor in factors:
        if factor <= 0:
            raise ValueError("Expected positive multiplier")
        if factor == 1.0:
            old, new = features._passed(before)[0], features._passed(after)[0]
        else:
            old = {k for k in a if a[k] <= factor}
            new = {k for k in b if b[k] <= factor}
        result[str(float(factor))] = {
            "before": len(old),
            "after": len(new),
            "gained": len(new - old),
            "lost": len(old - new),
        }
    return result


def trial_class(s):
    """Each fit contributes once, including a fit with no usable checkpoint."""
    if not s["audits"]:
        return "no_checkpoint"
    if any(not q["violations"] and q["gains"]["focal"] >= 2 for q in s["audits"]):
        return "two_or_more"
    if any(not q["violations"] and q["gains"]["focal"] for q in s["audits"]):
        return "one"
    if any(q["gains"].get("focal") for q in s["audits"]):
        return "would_break_protection"
    if any(q["gains"].get("partial") for q in s["audits"]):
        return "partial_only"
    return "no_focal_hit"


def best_upto(groups, slots, n: int, support: int):
    """Use identical screens and fit receipts. Vary only the group cap and support."""
    if n < 1 or support < 1:
        raise ValueError("Need a positive budget")
    policy = replace(select.POLICIES[select.PRIMARY], breadth=n, edit_support=support)
    work = Counter()
    for batch in select.batches(groups, policy):
        winners = []
        for i, mode, objective in batch:
            slot = slots[select.tag(i, mode, objective)]
            work.update(fits=1, calls=slot["calls"])
            winners.extend(
                q for q in slot["audits"] if select.passes(q, mode, policy, 0)
            )
        if winners:
            q = min(winners, key=select.preference)
            g = q["gains"]
            work.update(
                models=1,
                complete=g["complete"],
                focal=g["focal"],
                additions=int(batch[0][1] != "refit"),
            )
            return q, work
    return None, work


def opportunities(dest: Path, tags: list[str]):
    """All chemical, physical and anonymized presentations share the same loop."""
    sets, stage, profile = {}, Counter(), Counter()
    attempted = Counter()
    balance, eligible = [], []
    for t in tags:
        folder = dest / "full" / "runs" / t
        row = sealed_read(folder / "decision.json")
        if not row["decisions"]:
            continue
        ranking = sealed_read(folder / "ranking.json")["value"]
        groups = ranking["groups"]
        slots = {
            k: sealed_read(folder / (k + ".json"))["value"] for k in row["attempts"]
        }
        sets[t] = (groups, slots, row["decisions"])
        repeated = sum(g["misses"] >= 2 for g in groups)
        stage.update(
            groups=len(groups),
            recurring=repeated,
            candidates=ranking.get("directions", 0),
        )
        profile.update(["repeated" if repeated else "single" if groups else "no_miss"])
        for name, v in slots.items():
            i = int(name.split("-")[1])
            label = (
                "ordinary"
                if v["objective"] == "ordinary"
                else "single"
                if i >= repeated
                else "first_three"
                if i < 3
                else "later"
            )
            record = {
                "public": t,
                "rank": i + 1,
                "kind": groups[i]["kind"],
                "output": groups[i]["output"],
                "misses": groups[i]["misses"],
                "phase": label,
                "fit": name,
                "mode": v["mode"],
                "calls": v["calls"],
                "reason": v["stop"],
                "checkpoints": len(v["audits"]),
                "credit": trial_class(v),
            }
            eligible.append(record)
            attempted.update(calls=v["calls"], fits=1, audits=len(v["audits"]))
    max_groups = max(
        (sum(g["misses"] >= 2 for g in gs) for gs, _, _ in sets.values()), default=0
    )
    for n in range(1, max_groups + 1):
        for support in (2, 1):
            stats = Counter(
                dict.fromkeys(
                    ("fits", "calls", "models", "complete", "focal", "additions"), 0
                )
            )
            for groups, slots, selected in sets.values():
                winner, charges = best_upto(groups, slots, n, support)
                stats.update(charges)
                reference = (
                    select.PRIMARY
                    if n == 3 and support == 2
                    else ("repeated" if support == 2 else "single_edit")
                    if n == max_groups
                    else None
                )
                if reference:
                    pick = selected[reference]["selected"]
                    if (winner or {}).get("rule") != (pick or {}).get("rule"):
                        raise ValueError("Different winner under the original cap")
            balance.append({"groups": n, "support": support, **stats})
    return {
        "trigger": dict(profile),
        "screening": dict(stage),
        "charged": dict(attempted),
        "budgets": balance,
        "fits": eligible,
    }
