"""Commit all decisions before evaluating either full documents or short probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import interpretation_decision as admission
from autoformalism.staged_topology import content_hash
from scripts import run_constraint_reader as run
from scripts import score_clause_reader as preview
from scripts import score_grounded_reader as previous

solver = run.solver
reader = run.reader
MODES = ("first", "unique_only", "clarified")


def decide(item: dict, response: dict | None) -> dict:
    """Compare the same first reading with and without a clarification."""
    data, ids = item["data"], item["evidence"]
    raw, plan = item["prior"], item["plan"]
    packet = reader.role_evidence.relation_packet(data, ids)
    initial, issues = reader.grounded_reader.unpack(packet, raw)
    sources = {
        k: v["source"]
        for k, v in (raw or {}).get("relation", {}).items()
        if k != "kind"
    }
    first = {
        "relation": initial,
        "pointers": sources,
        "issues": issues,
        "accepted": not issues and initial != solver.UNKNOWN,
        "explicit": raw is not None and initial == solver.UNKNOWN,
    }
    out = {"first": first}
    for name, reply in (("unique_only", None), ("clarified", response)):
        solution, status = solver.select(data, ids, plan, reply)
        issue = admission.conflict(data, ids, solution)
        if issue:
            solution, status = solver.UNKNOWN, "citation_conflict"
        explicit = first["explicit"] and status == "unresolved"
        if status == "abstained" and reply:
            choice = reply["choice"]
            explicit = choice == "uncertain" or (
                isinstance(choice, dict) and choice["kind"] == "uncertain"
            )
        out[name] = {
            "relation": solution,
            "status": status,
            "veto": issue,
            "pointers": solver.citations(data, solution, raw),
            "accepted": solution != solver.UNKNOWN,
            "explicit": explicit,
        }
    return item | {"reply": response, "modes": out}


def evaluate(decision: dict, label: dict) -> dict:
    """Distinguish correct abstention, wrong assertion and lost requirement."""
    goal = label["relation"]
    outcome = decision["relation"]
    exact = (decision["explicit"] or decision["accepted"]) and outcome == goal
    support = label["support"]
    cited = exact and all(
        decision["pointers"].get(field) in support.get(field, [])
        for field, name in goal.items()
        if field != "kind" and name not in solver.SPECIAL
    )
    wrong = decision["accepted"] and not exact
    dismissal = outcome["kind"] == "no_requirement"
    return {
        "match": outcome == goal and (goal != solver.UNKNOWN or decision["explicit"]),
        "exact": exact,
        "supported": cited,
        "correct_abstention": exact and decision["explicit"],
        "accepted": decision["accepted"],
        "correct_accepted": exact and decision["accepted"],
        "wrong_positive": wrong and not dismissal,
        "wrong_dismissal": wrong and dismissal,
    }


def short_scores(path: Path, frozen: dict, labels: dict) -> dict:
    """Evaluate once per example, keeping failures in the denominator."""
    tasks = frozen["tasks"]
    if not labels or tasks.keys() != labels.keys():
        raise ValueError("Mismatched transfer set")
    rows = {}
    for key, item in tasks.items():
        label = labels[key]
        rows[key] = {
            "label": label,
            "retained": label["relation"] in item["plan"]["options"].values()
            if label["relation"] != solver.UNKNOWN
            else None,
            "scores": {m: evaluate(item["modes"][m], label) for m in MODES},
        }
    summary = {}
    for mode in MODES:
        values = [r["scores"][mode] for r in rows.values()]
        summary[mode] = {
            "total": len(values),
            **{k: sum(row[k] for row in values) for k in values[0]},
        }
    return sealed_write(
        path / "short-scores.json",
        {
            "decisions": frozen["artifact_sha256"],
            "labels": content_hash(labels),
            "tasks": rows,
            "summary": summary,
        },
    )["summary"]


def documents(
    path: Path, mode: str, cases: dict, docs: dict, replies: dict, sources: dict
) -> dict:
    """Keep candidate projection and training-only construction fixed across arms."""
    records = {}
    for key, (release, text, rows) in cases.items():
        name = f"{mode}/{key}"
        doc, reply = docs[name], replies.get(name, {})
        answers, bindings, notes = admission.resolve(text, rows, doc, reply)
        decision = preview._interpret(path, sources, key, text, rows, answers, bindings)
        records[key] = {
            "text": content_hash(text),
            "release": release,
            "targets": reader.clauses.prior.common_prompt._roles(rows)["targets"],
            "clauses": doc["data"]["lines"],
            "decision": decision,
            "raw": {"extract": answers, "resolve": bindings},
            "corrections": notes,
            "plans": doc["plans"],
            "reviews": reply,
            "questions": reader.questions(doc),
            "sign_review": doc.get("sign_review"),
        }
    return sealed_write(
        path / "interpretations.json",
        {
            "protocol": "constraint-reader-1",
            "mode": mode,
            "sources": sources,
            "training": content_hash({k: rows for k, (_, _, rows) in cases.items()}),
            "tasks": records,
        },
    )


def freeze(root: Path, arm: str) -> tuple[dict, dict]:
    """Read verified replies and public inputs only. Finish all arms before scoring."""
    cases, docs, probes, origin = run.inputs(root, arm)
    index = run.prepare(root / arm, docs, probes, origin)
    paired, short = run.receipts(root / arm, index)
    path = root / "results" / arm
    sources = {
        Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
        for m in (
            run,
            preview,
            preview.previous,
            preview.common_construction,
            reader.clauses.prior,
            previous,
        )
    }
    sources["admission"] = content_hash(Path(admission.__file__).read_text())
    sources["scorer"] = content_hash(Path(__file__).read_text())
    sources["plan"] = index["artifact_sha256"]
    decisions = sealed_write(
        path / "short-decisions.json",
        {
            "sources": sources,
            "tasks": {k: decide(v, short.get(k)) for k, v in probes.items()},
        },
    )
    full = {
        m: documents(path / m, m, cases, docs, paired, sources)
        for m in ("direct", "reviewed")
        if docs
    }
    return decisions, full


def score(root: Path, arm: str) -> dict:
    """Use the prior support audits only after the decisions have been sealed."""
    decisions, full = freeze(root, arm)
    path = root / "results" / arm
    scores = {}
    if full:
        reviews = run.prev.earlier.study.ROOT / "support-review.json"
        reference = json.loads(reviews.read_text())
        for name, frozen in full.items():
            scores[name] = previous.compare(path / name, frozen, reference)
    where = root / "fresh" if arm == "fresh" else run.prev.TRANSFER
    labels = json.loads((where / "labels.json").read_text())
    scores["probes"] = short_scores(path, decisions, labels)
    return sealed_write(path / "summary.json", scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=["archive", "fresh"])
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--freeze-only", action="store_true")
    args = cli.parse_args()
    if args.freeze_only:
        batch, _ = freeze(args.root, args.arm)
        print(batch["artifact_sha256"])
    else:
        print(json.dumps(score(args.root, args.arm), indent=2))
