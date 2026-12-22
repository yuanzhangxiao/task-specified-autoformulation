"""Minimum complexity in nested subsets of the original equation shortlist."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.fit_protection import lost_responses
from scripts.coupled_revision import records

from . import policy, shapes

LEVELS = ("simple", "responses", "features", "expanded")


def recover(folder: Path, value: dict) -> list[dict]:
    """Rebuild in search order. An old-policy pass can still fail extra checks."""
    pool = [value["stages"]["refit"]]
    for slot in value["slots"]:
        tag = slot["tag"]
        if not tag.startswith("expand") or not slot["audits"]:
            continue
        if tag not in value["receipts"] or Path(tag).name != tag:
            raise ValueError("Unknown expansion receipt")
        receipt = sealed_read(folder / (tag + ".json"))
        if receipt["artifact_sha256"] != value["receipts"][tag]:
            raise ValueError("Different expansion receipt")
        accepted = {q["id"]: q for q in receipt["value"]["admitted"]}
        for test in slot["audits"]:
            if test["violations"] or test["added_checks"]:
                continue
            if test["id"] not in accepted:
                raise ValueError("Missing admissible equation")
            pool.append(accepted.pop(test["id"]))
    stored = value["profiles"]["pool"]
    actual = [
        {"id": q["id"], "nmse": policy.error(q), "cost": list(policy.cost(q))}
        for q in pool
    ]
    records.same(stored, actual, "Changed equation shortlist")
    if len({r["id"] for r in pool}) != len(pool):
        raise ValueError("Duplicate checkpoint in equation shortlist")
    for stage, item in (
        ("simple", policy.simplest(pool)),
        ("expanded", min(pool, key=policy.error)),
    ):
        records.same(value["stages"][stage], item, "Different equation choice")
    return pool


def _describe(item, simpler):
    report = item["review"]["report"]
    pairs = report["contrasts"]["pairs"]
    return {
        "choice": item["id"],
        "nmse": policy.error(item),
        "cost": list(policy.cost(item)),
        "adequate": sum(p["adequate"] for p in pairs),
        "signs": sum(p["sign_ok"] for p in pairs),
        "retained": sum(
            v["reversal_retained"] for v in report["landmarks"] if v["observed_pair"]
        ),
        "captured": sum(v[0] for v in shapes.counts(report).values()),
        "gained": shapes.lost(report, simpler),
        "lost": shapes.lost(simpler, report),
        "new_responses": lost_responses(report, simpler),
        "lost_responses": lost_responses(simpler, report),
    }


def inspect(options: list[dict]) -> dict:
    """The lowest-error model belongs to every subset. Fix the same band for all."""
    if not options:
        raise ValueError("No admitted equation")
    best = min(options, key=policy.error)
    threshold = policy.error(best) + max(policy.ABS, policy.REL * policy.error(best))
    band = [q for q in options if policy.error(q) <= threshold]
    anchor = best["review"]["report"]
    responses = [q for q in band if not lost_responses(anchor, q["review"]["report"])]
    features = [q for q in responses if not shapes.lost(anchor, q["review"]["report"])]
    pools = {
        "simple": band,
        "responses": responses,
        "features": features,
        "expanded": [best],
    }
    simpler = policy.simplest(band)["review"]["report"]
    decisions = {
        k: _describe(policy.simplest(v), simpler) | {"eligible": len(v)}
        for k, v in pools.items()
    }
    costs = [decisions[k]["cost"] for k in LEVELS]
    if costs != sorted(costs):
        raise ValueError("Minimum cost decreased under more constraints")
    return {"count": len(options), "limit": threshold, **decisions}


def summarize(choices: dict):
    """Aggregate over assessed cases only. Callers also display unassessed counts."""
    active = [r for r in choices.values() if r is not None]
    scores = {}
    for key in LEVELS:
        a = [q[key] for q in active]
        scores[key] = {
            "terms": sum(q["cost"][2] for q in a),
            "mean": fmean(q["nmse"] for q in a) if a else None,
            "changed": sum(q[key]["choice"] != q["simple"]["choice"] for q in active),
            **{
                k: sum(q[k] for q in a)
                for k in ("adequate", "signs", "retained", "captured", "eligible")
            },
            **{
                k: sum(len(q[k]) for q in a)
                for k in ("gained", "lost", "new_responses", "lost_responses")
            },
        }
    return {
        "assessed": len(active),
        "total": len(choices),
        "pool": sum(q["count"] for q in active),
        "scores": scores,
        "choices": choices,
    }
