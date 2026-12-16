"""Replay the staged interpreter with and without independent role reviews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import grounded_reader as policy
from autoformalism.staged_topology import content_hash
from scripts import finish_role_reader, score_clause_reader
from scripts import run_grounded_reader as run


def collect(root: Path, index: dict, challenge: dict) -> tuple[dict, dict]:
    """Freeze the transfer decisions before reading either set of labels."""
    answers = run.earlier.study.cohort.complete(root / "review")
    paired, transfer = {}, {}
    for label, (arm, key, field) in index["map"].items():
        response = answers.get(label)
        if arm == "paired":
            paired.setdefault(key, {})[field] = response
        else:
            packet = run.transfer_packet(challenge[key])
            relation, issues = policy.unpack(packet, response)
            transfer[key] = {
                "raw": response,
                "relation": relation,
                "issues": issues,
                "accepted": not issues and relation["kind"] != "unresolved",
            }
    if transfer.keys() != challenge.keys():
        raise ValueError("Missing transfer example")
    frozen = sealed_write(
        root / "transfer-decisions.json",
        {
            "review": index["artifact_sha256"],
            "public": content_hash(challenge),
            "tasks": transfer,
        },
    )
    return paired, frozen


def freeze(root: Path, cases: dict, base: dict, review: dict | None) -> dict:
    """Replay the same preflight and construction projection for each arm."""
    records = {}
    sources = {
        Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
        for m in (
            policy,
            policy.audit,
            policy.role_reader,
            policy.clauses,
            policy.clauses.prior,
            run,
            score_clause_reader,
            score_clause_reader.previous,
            score_clause_reader.common_construction,
        )
    }
    sources["scorer"] = content_hash(Path(__file__).read_text())
    for k, (release, text, rows) in cases.items():
        follow = review[k] if review is not None else None
        a, b, notes, audit = policy.repair(text, rows, base[k], follow)
        decision = score_clause_reader._interpret(root, sources, k, text, rows, a, b)
        records[k] = {
            "text": content_hash(text),
            "release": release,
            "targets": policy.clauses.prior.common_prompt._roles(rows)["targets"],
            "clauses": policy.clauses.clauses(text),
            "decision": decision,
            "raw": {"extract": a, "resolve": b},
            "corrections": notes,
            "checks": audit,
            "reviews": follow,
        }
    return sealed_write(
        root / "interpretations.json",
        {
            "protocol": "role-evidence-1",
            "sources": sources,
            "baseline": content_hash(base),
            "training": content_hash({k: r for k, (_, _, r) in cases.items()}),
            "new_reviews": review is not None,
            "tasks": records,
        },
    )


def compare(root: Path, frozen: dict, references: dict) -> dict:
    """Keep the published field, mechanism and citation scores unchanged."""
    rows = frozen["tasks"]
    if rows.keys() != references.keys():
        raise ValueError("Different review cohort")
    scores = score_clause_reader.compare(root, frozen)["tasks"]
    checks = {
        k: score_clause_reader.evidence_audit(v, references[k]) for k, v in rows.items()
    }
    sealed_write(
        root / "citations.json",
        {
            "readings": frozen["artifact_sha256"],
            "tasks": checks,
            "reference": content_hash(references),
        },
    )
    valid = {k for k, v in scores.items() if v["expanded_exact"]}
    errors = {k for k, v in scores.items() if v["candidate"] and k not in valid}
    return score_clause_reader.previous.metrics(list(scores.values())) | {
        "supported": sum(
            bool(checks[k]["cited"]) and all(checks[k]["cited"].values()) for k in valid
        ),
        "misses": sorted(set(rows) - valid),
        "wrong_previews": sorted(errors),
        "original": sum(k.endswith("/original") for k in valid),
        "reworded": sum(k.endswith("/independent") for k in valid),
        "hash": frozen["artifact_sha256"],
    }


def transfer_scores(root: Path, frozen: dict, labels: dict) -> dict:
    """Separate correctness from a valid pointer to a symbol or reviewed clause."""
    if labels.keys() != frozen["tasks"].keys():
        raise ValueError("Missing transfer label")
    checked = {}
    for key, row in frozen["tasks"].items():
        label = labels[key]
        kind = label["relation"]["kind"]
        match = row["raw"] is not None and row["relation"] == label["relation"]
        roles = (row["raw"] or {}).get("relation", {})
        cited = (
            match
            and not row["issues"]
            and all(
                roles[name]["source"] in ids
                for name, ids in label["support"].items()
                if label["relation"].get(name) not in {"none", "latent"}
            )
        )
        checked[key] = {
            "expected": kind,
            "match": match,
            "supported": cited,
            "unsupported_positive": row["accepted"]
            and row["relation"]["kind"] != "no_requirement"
            and not match,
        }
    return sealed_write(
        root / "transfer-scores.json",
        {
            "frozen": frozen["artifact_sha256"],
            "labels": content_hash(labels),
            "tasks": checked,
            "summary": {
                "total": len(checked),
                **{
                    k: sum(s[k] for s in checked.values())
                    for k in ("match", "supported", "unsupported_positive")
                },
            },
        },
    )["summary"]


def score(root: Path, fetch: bool = False) -> dict:
    """Fetching only follows an existing submission. No generation on resume."""
    cases, base, challenge = run.load()
    idx = run.prepare(root, cases, base, challenge)
    ready = finish_role_reader.ready(root / "review", fetch)
    outputs = {"runtime": freeze(root / "runtime", cases, base, None)}
    if ready:
        reviews, transfer = collect(root, idx, challenge)
        outputs["combined"] = freeze(root / "combined", cases, base, reviews)
    support = json.loads((run.earlier.study.ROOT / "support-review.json").read_text())
    metrics = {}
    for arm, frozen in outputs.items():
        metrics[arm] = compare(root / arm, frozen, support)
    if ready:
        labels = json.loads((run.TRANSFER / "labels.json").read_text())
        metrics["transfer"] = transfer_scores(root, transfer, labels)
    return sealed_write(
        root / ("summary.json" if ready else "runtime-only.json"),
        {
            "complete": ready,
            "plan": idx["artifact_sha256"],
            "arms": metrics,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    print(json.dumps(score(args.root, args.fetch), indent=2))
