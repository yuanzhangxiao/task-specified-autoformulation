"""Score reviewed intermediate records and frozen 20B contracts separately."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import compile_formal_reader as compiler
from scripts import score_grounded_reader as previous

run = compiler.run
rel = compiler.rel


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def control(root: Path, tasks: dict) -> dict:
    """The human-specified control never supplies choices to a live prompt."""
    ideal = _load(root / "reference/ideal.json")
    if set(ideal) != {k for k in tasks if not k.startswith("documents/")}:
        raise ValueError("Changed reference cohort")
    records = {}
    for key, d in ideal.items():
        reviewed = run.lang.interpret(
            tasks[key]["data"],
            tasks[key]["spans"],
            {n: d[n] for n in ("quantities", "instructions")},
        )
        records[key] = rel.compile_contract(reviewed, d["relations"])
    return sealed_write(
        root / "control/compiled.json",
        {
            "references": content_hash(ideal),
            "public": content_hash(tasks),
            "sources": compiler.fingerprint(run.lang, rel),
            "tasks": records,
        },
    )


def _normalize(s: str) -> str:
    return " ".join(s.casefold().strip(" `.,;:").split())


def grounding(contract: dict, ref: dict) -> dict:
    """Exact accepted phrases are a deliberately strict proxy for meaning."""
    result = {}
    for symbol, alternatives in ref.items():
        row = contract["quantities"].get(symbol)
        options = alternatives if isinstance(alternatives, list) else [alternatives]
        result[symbol] = bool(
            row
            and row["description"]
            and _normalize(row["phrase"]) in {_normalize(opt) for opt in options}
        )
    return result


def single(contract: dict, truth: dict, reference: dict) -> dict:
    """Preserve exact earlier scoring plus stricter tests of force and roles."""
    claim = contract["statements"]["m1"]
    expected = truth["relation"]
    choice = rel.project(claim)
    explicit = claim["relation"]["type"] == "unclear" or claim["force"] == "unclear"
    missing = any(
        s.endswith("missing answer") or s.endswith("incomplete")
        for s in contract["issues"]
    )
    match = (
        not missing
        and choice == expected
        and (
            not contract["issues"]
            or (
                explicit
                and choice == rel.UNKNOWN
                and set(contract["issues"]) == {"m1 unresolved"}
            )
        )
    )
    supported = match and all(
        any(
            i in contract["quantities"][symbol]["evidence"]
            for i in truth["support"][role]
        )
        for role, symbol in expected.items()
        if role != "kind" and symbol not in {"none", "latent"}
    )
    accepted = choice != rel.UNKNOWN and not contract["issues"]
    return {
        "match": match,
        "supported": supported,
        "force": "instructions incomplete" not in contract["issues"]
        and claim["force"] == reference["force"],
        "joint": match and claim["force"] == reference["force"],
        "accepted": accepted,
        "wrong_accepted": accepted and not match,
        "wrong_positive": accepted and not match and choice["kind"] != "no_requirement",
        "wrong_dismissal": accepted
        and not match
        and choice["kind"] == "no_requirement",
        "missing": missing,
        "answer": choice,
        "reference": expected,
        "expected_force": reference["force"],
    }


def _tuple(statement: dict) -> tuple:
    r = statement["relation"]
    return (
        statement["force"],
        r["type"],
        r.get("source"),
        r.get("target"),
        r.get("delay"),
        r.get("feedback"),
    )


def independent(contract: dict, ref: dict) -> dict:
    """Compare every influence including prohibitions and permissions."""
    expected = [
        (r["force"], "influence", r["source"], r["target"], r["delay"], "unspecified")
        for r in ref["claims"]
    ]
    predicted = [_tuple(s) for s in contract["statements"].values()]
    citations = Counter(
        (effect, r["evidence"])
        for effect, r in zip(expected, ref["claims"], strict=True)
    )
    supplied = Counter(
        (_tuple(s), i) for s in contract["statements"].values() for i in s["evidence"]
    )
    hidden = {k for k, v in contract["quantities"].items() if v["group"] == "hidden"}
    exact = (
        not contract["issues"]
        and Counter(predicted) == Counter(expected)
        and hidden == set(ref["hidden"])
    )
    return {
        "match": exact,
        "supported": exact and citations == supplied,
        "hidden": hidden == set(ref["hidden"]),
        "force_lines": Counter((eff[0], line) for eff, line in supplied.elements())
        == Counter((eff[0], line) for eff, line in citations.elements()),
        "correct_claims": sum((Counter(predicted) & Counter(expected)).values()),
        "expected_claims": len(expected),
        "returned_claims": len(predicted),
        "correct_cited": sum((citations & supplied).values()),
        "expected_hidden": sorted(ref["hidden"]),
        "expected": ref["claims"],
    }


def evaluate(root: Path, compiled: dict, folder: str) -> dict:
    """Count malfunction, abstention and incorrect assertion separately."""
    rows, summary, identities = {}, {}, {}
    for cohort in ("archive", "fresh", "blind"):
        directory = (
            run.old.prev.TRANSFER if cohort == "archive" else run.old.ROOT / "fresh"
        )
        if cohort == "blind":
            directory = root / "blind"
        labels = _load(directory / "labels.json")
        refs = (
            labels
            if cohort == "blind"
            else _load(root / "reference" / f"{cohort}.json")
        )
        if refs.keys() != labels.keys() or {
            k.split("/", 1)[1] for k in compiled["tasks"] if k.startswith(cohort + "/")
        } != set(labels):
            raise ValueError("Mismatched reference set")
        identities[cohort] = content_hash([labels, refs])
        stats = Counter()
        for key, label in labels.items():
            k = f"{cohort}/{key}"
            contract = compiled["tasks"][k]
            row = (
                independent(contract, label)
                if cohort == "blind"
                else single(contract, label, refs[key])
            )
            correct = grounding(contract, refs[key]["names"])
            stats.update({k: int(v) for k, v in row.items() if isinstance(v, int)})
            stats.update(total=1, phrases=sum(correct.values()), names=len(correct))
            rows[k] = row | {"grounding": correct}
        summary[cohort] = dict(stats)
    return sealed_write(
        root / folder / "scores.json",
        {
            "contracts": compiled["artifact_sha256"],
            "reference": identities,
            "score_source": content_hash(Path(__file__).read_text()),
            "tasks": rows,
            "summary": summary,
        },
    )


def score(root: Path, manual: bool = False) -> dict:
    if manual:
        ideal = control(root, run.cases(root))
        return evaluate(root, ideal, "control")["summary"]
    frozen = sealed_read(root / "contracts.json")
    docs = sealed_read(root / "documents/interpretations.json")
    if docs["formal"] != frozen["artifact_sha256"]:
        raise ValueError("Documents and contract differ")
    scores = evaluate(root, frozen, "results")["summary"]
    support = _load(run.old.prev.earlier.study.ROOT / "support-review.json")
    scores["documents"] = previous.compare(root / "documents", docs, support)
    return sealed_write(
        root / "results/summary.json",
        {"scores": scores, "contracts": frozen["artifact_sha256"]},
    )["scores"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--control", action="store_true")
    args = cli.parse_args()
    print(json.dumps(score(args.root, args.control), indent=2))
