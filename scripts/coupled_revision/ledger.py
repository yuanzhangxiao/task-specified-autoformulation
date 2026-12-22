"""Reconstruct budgets and selection from individual coefficient and audit receipts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash

from . import protocol, records, review, system, trial


def _terms(cards):
    return [c["term"] if c else None for c in cards]


def _models(inc, term, receipt):
    model = inc["model"]
    if term is not None:
        model = {"point": [*model["point"], 0.0], "terms": [*model["terms"], term]}
    return [
        system.shift(model, receipt["coords"], np.asarray(receipt["steps"]), z)
        for z in receipt["checkpoints"]
    ]


def verify_slot(folder: Path, key: str, grid, base, inc, order, slot, proposed, log):
    """Verify the exact branch entering a slot and re-adjudicate its saved results."""
    config = [key, grid, base["model"], inc["model"], order, proposed, slot]
    plan = content_hash(config)
    tag = f"fit-{slot}-{plan[:20]}"
    intent = sealed_read(folder / f"{tag}-intent.json")
    records.same(intent["identity"], config, "Changed fit intent")
    if (log["slot"], log["mode"], log["tag"], log["key"], log["term"]) != (
        slot,
        trial.SLOTS[slot],
        tag,
        plan,
        proposed,
    ):
        raise ValueError("Changed slot allocation")
    fit = trial.source(folder, tag, plan)
    diagnostics = fit["diagnostics"]
    if (
        not 0 <= log["calls"] == fit["calls"] <= trial.LIMIT
        or log["derivative_replays"] != fit["derivative_replays"]
        or len(fit["checkpoints"]) > 3
        or log["status"]
        != diagnostics.get("stop", diagnostics.get("status", "returned"))
    ):
        raise ValueError("Changed fit budget or outcome")
    models = _models(inc, proposed, fit)
    records.same(models, fit.get("models", []), "Changed coefficient step")
    promoted = []
    calls = 0
    for i, (audit, model) in enumerate(zip(log["audits"], models, strict=True)):
        label = f"{tag}-audit{i}"
        row = trial.source(folder, label, content_hash([plan, model]))
        records.same(model, row["model"], "Checkpoint coefficients do not match")
        test = row["review"]
        calls += test["integrations"]
        issues = review.compare(test, base["review"], inc["review"])
        expected = {
            "id": label,
            "nmse": test.get("report", {}).get("nmse"),
            "violations": issues,
        }
        records.same(audit, expected, "Promotion log differs")
        records.same(issues, row["violations"], "Changed promotion gate")
        if not issues:
            promoted.append({"id": label, "model": model, "review": test})
    if calls != log["integrations"]:
        raise ValueError("Wrong audit budget")
    return promoted


def recount(folder, key, parent, arms, contest):
    """Recount the three rounds, charging one logical slot even when shared."""

    def load(k):
        return trial.source(folder, k, key)

    base = parent["base"]
    first, second = load("round_one"), load("round_two")
    before, other = load("initial_profile"), load("refit_profile")
    for k in ("refit", "bank", "packet", "activation"):
        records.same(second.get(k), contest.get(k), "Changed control evidence")
    counts = {}
    for arm, entry in arms.items():
        inc = base
        rounds = [
            (protocol.FIRST, before, None),
            (protocol.WIDE, first, None if arm == "A" else "bank"),
            (
                protocol.FINAL,
                {"A": other, "B": second, "C": contest}[arm],
                {"A": None, "B": "bank", "C": "combined"}[arm],
            ),
        ]
        results = []
        for indices, info, field in rounds:
            candidates = [inc]
            terms = (
                [None] * len(indices)
                if field is None
                else _terms(protocol.cards(info, field))
            )
            for slot, term in zip(indices, terms, strict=True):
                candidates.extend(
                    verify_slot(
                        folder,
                        key,
                        parent["grid"],
                        base,
                        inc,
                        info["refit"],
                        slot,
                        term,
                        entry["slots"][slot],
                    )
                )
            # Minimize fine-grid error, then complexity. Earlier choices win ties.
            best = min(
                range(len(candidates)),
                key=lambda i: (
                    round(candidates[i]["review"]["report"]["nmse"], 12),
                    len(candidates[i]["model"]["terms"]),
                    i,
                ),
            )
            inc = candidates[best]
            results.append(
                {
                    "winner": inc["id"],
                    "eligible_trials": len(candidates) - 1,
                    "nmse": inc["review"]["report"]["nmse"],
                }
            )
        records.same(inc, {k: entry[k] for k in inc}, "Different winning model")
        if (
            results[0]["winner"] != load("common")["winner"]["id"]
            or results[1]["winner"] != entry["intermediate"]
        ):
            raise ValueError("Different intermediate promotion")
        counts[arm] = results
    charged = {slot["tag"] for t in arms.values() for slot in t["slots"]}
    if {
        p.name.removesuffix("-intent.json") for p in folder.glob("fit-*-intent.json")
    } != charged:
        raise ValueError("Unaccounted physical fitting slots")
    return counts


def cost(rows: list[dict]) -> dict:
    """Count events only in performance metrics. One fit call spans all events."""
    audits = [a for row in rows for a in row["audits"]]
    failures = [a for a in audits if a["violations"]]
    return {
        "slots": len(rows),
        "operations": dict(
            Counter((r["term"] or {}).get("source", "refit") for r in rows)
        ),
        "calls": sum(r["calls"] for r in rows),
        "max_calls": max((r["calls"] for r in rows), default=0),
        "status": dict(Counter(r["status"] for r in rows)),
        "derivative_replays": sum(r["derivative_replays"] for r in rows),
        "integrations": sum(r["integrations"] for r in rows),
        "checkpoints": len(audits),
        "failed": len(failures),
        "rejection_tags": dict(
            Counter(v.split("/")[0] for a in failures for v in a["violations"])
        ),
    }
