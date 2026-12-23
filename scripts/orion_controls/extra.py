"""One registered feature pass, starting at the frozen joint decision.

Use the existing LAST_PASS rule unchanged. If g complete feature types recur
across training events (at most seven per output), try g coefficient refits
and, only if none qualifies, at most g term and g route fits. All candidates
share the same incumbent. Each fit permits 36 calls and three audits. Stop
after one decision including rejection by the two-grid deletion check.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.coupled_revision import trial
from scripts.feature_revision import depth, features, one_pass
from scripts.feature_revision import select as selection
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import (
    alignment,
    continuation,
    detached,
    policy,
    shapes,
)


def identity() -> dict:
    """Bind this adapter and the previously specified one-pass policy."""
    return {
        "adapter": detached._digest(Path(__file__)),
        "pass": one_pass.identity(),
        "source": depth.SOURCE,
        "calls": trial.LIMIT,
        "audits": 3,
        "slots_per_recurrent_group": 3,
    }


def _commitments(folder: Path, job: dict) -> list[dict]:
    """Recover the entire sequence of protected fits from read-only receipts."""
    prefix = job["prefix"]
    anchors, chosen = continuation.pick(folder, prefix)
    if not anchors:
        anchors = alignment._anchors(folder, prefix)
    if [p["id"] for p in anchors] != job["result"]["anchors"] or anchors[-1][
        "id"
    ] != chosen:
        raise ValueError("Changed primary commitments")
    return anchors


def _ledger(folder: Path, work: dict, groups: int) -> tuple[list[dict], dict]:
    """Count only work performed by this pass, including unsuccessful attempts."""
    if not groups:
        if work != {"groups": 0, "fits": 0, "calls": 0}:
            raise ValueError("Unexpected work without recurrence")
        return [], {}
    ranking = sealed_read(folder / "ranking.json")["value"]
    options = ranking["groups"]
    repeated = [g for g in options if g["misses"] >= 2]
    if len(repeated) != groups or work["groups"] != groups:
        raise ValueError("Changed recurrent opportunities")
    batches = list(selection.batches(options, selection.POLICIES[depth.SOURCE]))
    tags = [[selection.tag(*step) for step in batch] for batch in batches]
    if (
        work["slots"] not in (tags[0], tags[0] + tags[1])
        or len(work["slots"]) > 3 * groups
    ):
        raise ValueError("Unexpected feature slots")
    rows = []
    for tag in work["slots"]:
        fit = sealed_read(folder / (tag + ".json"))["value"]
        audits = fit["audits"]
        calls = fit["calls"]
        if (
            fit["tag"] != tag
            or type(calls) is not int
            or not 0 <= calls <= trial.LIMIT
            or len(audits) > 3
        ):
            raise ValueError("Invalid feature slot or budget")
        rows.append(
            {
                "tag": tag,
                "mode": fit["mode"],
                "calls": calls,
                "audits": len(audits),
                "integrations": fit["integrations"],
                "derivative_replays": fit["extra"],
                "stop": fit["stop"],
                "violations": dict(
                    Counter(reason for a in audits for reason in a["violations"])
                ),
            }
        )
    totals = {
        k: sum(row[k] for row in rows) for k in ("calls", "audits", "integrations")
    }
    totals.update(fits=len(rows), extra=sum(r["derivative_replays"] for r in rows))
    if any(work[k] != v for k, v in totals.items()):
        raise ValueError("Feature work totals differ")
    return rows, {
        "screen": work["screen"],
        "directions": ranking.get("directions"),
        "screen_failure": ranking.get("diagnostic"),
        "excluded": ranking.get("excluded", {}),
        "offered_terms": sum("term" in g for g in repeated),
        "offered_routes": sum("route" in g for g in repeated),
    }


def select(
    study: shapes.Study | None,
    proof: dict,
    folder: Path,
    key: str,
    job: dict,
    *,
    primary_folder: Path,
) -> dict:
    """Apply the single deployment policy to an authenticated primary job.

    The caller owns the results lock and verifies the original job and input
    identities. The primary directory is used only to read prior commitments.
    """
    cold.separate(folder, [primary_folder])
    prior = job["result"]
    if prior is None:
        return {
            "rule": None,
            "graph": job["original_graph"],
            "report": None,
            "eligible": False,
            "status": "ineligible",
            "reason": job["reason"],
            "slots": [],
            "details": {"groups": 0, "slot_cap": 0},
        }
    if study is None:
        raise ValueError("Missing adapter for a previously supported decision")
    anchors = _commitments(primary_folder, job)
    groups = features.groups(prior["report"])
    count = sum(g["misses"] >= 2 for g in groups)
    if count > len(features.KINDS) * len(study.team.law.targets):
        raise ValueError("Invalid number of feature groups")
    result = one_pass._revision(study, proof, job, anchors, folder, key, False)[
        "result"
    ]
    slots, details = _ledger(folder, result["effort"], count)
    before, after = prior["rule"], result["rule"]
    cost = [b - a for a, b in zip(policy.cost(before), policy.cost(after), strict=True)]
    outcome = result["recovery"]["outcome"]
    changed = before != after
    if changed != (outcome in ("refit", "term", "route")) or (not count and changed):
        raise ValueError("Decision inconsistent with the accepted change")
    return {
        "rule": after,
        "graph": result["graph"],
        "report": result["report"],
        "eligible": bool(count),
        "status": "changed" if changed else "retained" if count else "ineligible",
        "reason": outcome,
        "slots": slots,
        "details": {
            "groups": count,
            "isolated_groups": len(groups) - count,
            "slot_cap": 3 * count,
            "protected_anchors": prior["anchors"],
            "incremental_cost": cost,
            "added_coefficients": len(after["model"]["point"])
            - len(before["model"]["point"]),
            "candidate_review": result["recovery"],
            "baseline_features": features.summarize(prior["report"]),
            "final_features": features.summarize(result["report"]),
            **details,
        },
    }
