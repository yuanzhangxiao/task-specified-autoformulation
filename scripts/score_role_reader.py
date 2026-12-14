"""Replay the separate decisions alone and together, freezing before evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import common_construction, explicit_policies, role_reader
from autoformalism.staged_topology import content_hash
from scripts import run_role_reader as trial
from scripts import score_clause_reader as old

# All arms start with identical duplicate suppression. No selection using scores.
ARMS = {
    "direct": {"use_roles": False, "use_policy": False},
    "policy-questions": {"use_roles": False, "use_direct": False},
    "policy": {"use_roles": False},
    "roles-only": {"use_direct": False, "use_policy": False},
    "combined": {},
}


def freeze(root: Path, cases: dict, parent: Path, *, direct_only: bool = False) -> dict:
    """Replay each combination with the same cached answers."""
    index, answers, parts, packets = trial.prepare(root, cases, parent)
    if direct_only:
        receipts = {k: dict.fromkeys(v) for k, v in packets.items()}
        usage = {}
    else:
        receipts = trial.study.receipts(root / "roles", index)
        usage = trial.study.transport.audit(root / "roles") if index["requests"] else {}
    sources = {
        Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
        for m in (
            trial,
            old,
            old.previous,
            role_reader,
            role_reader.clauses,
            role_reader.clauses.prior,
            explicit_policies,
            common_construction,
        )
    }
    sources["scoring"] = content_hash(Path(__file__).read_text())
    frozen = {}
    for name, options in ARMS.items():
        if direct_only and name != "direct":
            continue
        records = {}
        consumed = {}
        for key, (release, text, rows) in cases.items():
            a, b, notes = role_reader.refine(
                text, rows, answers[key], parts[key], receipts[key], **options
            )
            for field, packet in packets[key].items():
                flag = (
                    "use_roles"
                    if "choice" in packet["schema"]["properties"]
                    else "use_policy"
                )
                if options.get(flag, True) and usage:
                    label = index["tasks"][key]["calls"][field]
                    consumed[label] = usage[label]
            decision = old._interpret(root, sources, key, text, rows, a, b)
            records[key] = {
                "text": content_hash(text),
                "release": release,
                "targets": role_reader.clauses.prior.common_prompt._roles(rows)[
                    "targets"
                ],
                "clauses": role_reader.clauses.clauses(text),
                "raw": {"extract": a, "resolve": b},
                "decision": decision,
                "corrections": notes,
                "questions": {
                    field: {"packet": packet, "answer": receipts[key][field]}
                    for field, packet in packets[key].items()
                }
                if name == "combined"
                else {},
            }
        path = root if name == "combined" else root / name
        frozen[path] = sealed_write(
            path / "interpretations.json",
            {
                "protocol": "public-role-reader-v1",
                "arm": name,
                "settings": options,
                "sources": sources,
                "indices": {"roles": index["artifact_sha256"]},
                "usage": {"roles": consumed},
                "tasks": records,
            },
        )
    return frozen


def score(
    root: Path, cases: dict, parent: Path, support: Path, *, direct_only: bool = False
) -> dict:
    """Use reviewed labels solely to score the locked decisions."""
    studies = freeze(root, cases, parent, direct_only=direct_only)
    reviews = json.loads(support.read_text())
    summary = {}
    for path, frozen in studies.items():
        if reviews.keys() != frozen["tasks"].keys():
            raise ValueError("Different citation review cohort")
        scores = old.compare(path, frozen)["tasks"]
        audit = sealed_write(
            path / "citations.json",
            {
                "readings": frozen["artifact_sha256"],
                "reference": content_hash(reviews),
                "tasks": {
                    k: old.evidence_audit(row, reviews[k])
                    for k, row in frozen["tasks"].items()
                },
            },
        )
        summary[frozen["arm"]] = old.previous.metrics(list(scores.values())) | {
            "supported": sum(
                s["expanded_exact"]
                and bool(audit["tasks"][k]["cited"])
                and all(audit["tasks"][k]["cited"].values())
                for k, s in scores.items()
            ),
            "readings": frozen["artifact_sha256"],
            "extra_calls": len(frozen["usage"]["roles"]),
        }
    dest = root / "direct" if direct_only else root
    return sealed_write(dest / "ablation.json", {"summary": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    cli.add_argument("--parent", type=Path, default=trial.study.ROOT)
    cli.add_argument("--folder", type=Path, default=trial.study.cohort.REWRITES)
    cli.add_argument("--direct-only", action="store_true")
    args = cli.parse_args()
    cases = trial.study.cohort.pairs(args.folder)
    print(
        json.dumps(
            score(
                args.root,
                cases,
                args.parent,
                args.parent / "support-review.json",
                direct_only=args.direct_only,
            ),
            indent=2,
        )
    )
