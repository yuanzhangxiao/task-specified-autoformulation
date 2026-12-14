"""Freeze clause-level readings and construction before post hoc evaluation."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import common_construction, discovery_checks
from autoformalism.staged_topology import content_hash
from scripts import run_clause_reader as trial
from scripts import score_prose_reader as previous
from scripts.run_public_cstr_discovery import checkpoint


def _interpret(
    root: Path,
    sources: dict,
    key: str,
    text: str,
    rows: list[dict],
    answers: dict,
    bindings: dict,
) -> dict:
    """Cache identical construction inputs across the two readings."""
    decision = trial.reader.interpret(text, rows, answers, bindings)
    if "candidate" in decision:
        contract = decision["candidate"]
        roles = tuple(decision["reply"][k] for k in decision["evidence"]["obligations"])
        identity = content_hash([key, contract, rows, 24, roles, sources])
        decision["construction"] = checkpoint(
            root / "previews",
            identity,
            identity,
            partial(previous._preview, contract, rows, roles),
        )
    return decision


def freeze(root: Path, cases: dict, *, kind_first: bool = False) -> dict:
    """Validate the two request chains and rerun the same training-only constructor."""
    first = trial.extract(root, cases)
    answers = trial.receipts(root / "extract", first)
    second = trial.resolve(root, cases, first, answers)
    shared = root
    if kind_first:
        second = trial.kind_first(root, second)
        root = root / "kind-first"
    bindings = trial.receipts(root / "resolve", second)
    stages = {"extract": first, "resolve": second}
    reader = trial.reader
    sources = {
        Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
        for m in (reader, reader.prior, previous, common_construction)
    }
    records = {}
    for key, (release, text, rows) in cases.items():
        arguments = (root, sources, key, text, rows)
        raw = {"extract": answers[key], "resolve": bindings[key]}
        records[key] = {
            "decision": _interpret(*arguments, answers[key], bindings[key]),
            "raw": raw,
            "release": release,
            "text": content_hash(text),
            "clauses": reader.clauses(text),
            "targets": reader.prior.common_prompt._roles(rows)["targets"],
        }
        cleaned, parts, drops = reader.collapse_identical(answers[key], bindings[key])
        if drops:
            records[key]["replay"] = {
                "duplicates": drops,
                "decision": _interpret(*arguments, cleaned, parts),
            }
    return sealed_write(
        root / "interpretations.json",
        {
            "protocol": "clause-reading-1",
            "sources": sources,
            "indices": {k: v["artifact_sha256"] for k, v in stages.items()},
            "usage": {
                k: trial.transport.audit((shared if k == "extract" else root) / k)
                if v["requests"]
                else {}
                for k, v in stages.items()
            },
            "tasks": records,
            "training_guards": {
                "mean_nmse": discovery_checks.MEAN_LIMIT,
                "pointwise": discovery_checks.POINTWISE,
            },
        },
    )


def evidence_audit(record: dict, review: dict) -> dict:
    """Compare citation locations to independent support sets after selection.

    A hit only locates an accepted span. It does not certify the role bindings
    or the truth of the interpretation. Every clause in one alternative is needed.
    """
    if review["text_sha256"] != record["text"]:
        raise ValueError("Evidence review is for another wording")
    evidence = record["decision"].get("evidence", {})
    quotes: dict[str, list] = {}
    for k, v in evidence.items():
        if k == "obligations":
            for claim in v.values():
                quotes.setdefault("obligations." + claim["kind"], []).append(
                    claim["evidence"]
                )
        elif k in ("inputs", "nonnegative"):
            for name, claim in v.items():
                if claim["value"] not in ("unspecified", "unresolved"):
                    quotes[f"{k}.{name}"] = [[claim["evidence"]]]
        elif isinstance(v, dict) and v["value"] not in ("unspecified", "unresolved"):
            quotes[k] = [[v["evidence"]]]
    selected = record["raw"]["extract"]["mechanisms"] or {"obligations": []}
    selections = [row["evidence"] for row in selected["obligations"]]
    found, cited = {}, {}
    for field, choices in review["claims"].items():
        if not choices or any(
            not group or not set(group) <= record["clauses"].keys() for group in choices
        ):
            raise ValueError("Unknown or empty support set")
        cited[field] = any(
            set(group) <= set(ids) for group in choices for ids in quotes.get(field, [])
        )
        if field.startswith("obligations."):
            found[field] = any(
                set(group) <= set(ids) for group in choices for ids in selections
            )
    return {"extracted": found, "cited": cited}


def compare(root: Path, frozen: dict) -> dict:
    """Use the previous study's role, initialization and sign comparisons."""
    from scripts import review_interpreted_routes as review

    records = {}
    for key, row in frozen["tasks"].items():
        packet = trial.cohort.previous.base.PUBLIC / row["release"]
        original = (packet / "proposer_prompt.txt").read_text()
        if (
            content_hash(original)
            != frozen["tasks"][key.rsplit("/", 1)[0] + "/original"]["text"]
        ):
            raise ValueError("Changed source text")
        decision = row["decision"]
        reply = decision.get("reply", {})
        expected = review.audit_reply(packet, reply)["expected"]
        comp = previous.comparison(reply, expected)
        detail = previous._additional(
            original,
            expected,
            row["raw"]["extract"]["conditions"] or {},
            row["targets"],
        )
        records[key] = comp | {
            "status": decision["status"],
            "route": decision["route"],
            "candidate": bool(decision.get("construction", {}).get("shortlist")),
            "rule_accepted": "contract" in decision,
            "additional": detail,
            "label": expected,
            "expanded_exact": comp["exact"]
            and all(detail.values())
            and not decision.get("issues"),
        }
        if "replay" in row:
            rerun = row["replay"]["decision"]
            adjusted = previous.comparison(rerun.get("reply", {}), expected)
            records[key]["replay"] = adjusted | {
                "expanded_exact": adjusted["exact"]
                and all(detail.values())
                and not rerun.get("issues"),
                "candidate": bool(rerun.get("construction", {}).get("shortlist")),
            }
    return sealed_write(
        root / "comparison.json",
        {"readings": frozen["artifact_sha256"], "tasks": records},
    )


def score(
    root: Path, folder: Path, support: Path | None = None, *, kind_first: bool = False
) -> dict:
    frozen = freeze(root, trial.cohort.pairs(folder), kind_first=kind_first)
    if kind_first:
        root = root / "kind-first"
    result = compare(root, frozen)
    if support is not None:
        label = json.loads(support.read_text())
        if label.keys() != frozen["tasks"].keys():
            raise ValueError("Mismatched evidence review cohort")
        sealed_write(
            root / "citations.json",
            {
                "readings": frozen["artifact_sha256"],
                "reference": content_hash(label),
                "tasks": {
                    k: evidence_audit(row, label[k])
                    for k, row in frozen["tasks"].items()
                },
            },
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    cli.add_argument("--folder", type=Path, default=trial.cohort.REWRITES)
    cli.add_argument("--support-review", type=Path)
    cli.add_argument("--kind-first", action="store_true")
    args = cli.parse_args()
    output = score(
        args.root, args.folder, args.support_review, kind_first=args.kind_first
    )
    for variant in ("original", "independent"):
        group = [v for k, v in output["tasks"].items() if k.endswith("/" + variant)]
        print(variant, previous.metrics(group))
