"""Score frozen staged interpretations. No generation, fitting or held-out data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import score_formal_reader as prior

ROOT = Path("output/staged-reader-20261216")
ARMS = ("whole", "serial")
SHORT = ("archive", "fresh")


def _effect(claim: dict) -> tuple:
    """Compare every qualifier, including the direction of forbidden effects."""
    return claim["force"], content_hash(claim["relation"])


def _roles(claim: dict) -> tuple:
    """Keep typed participant assignments separate from timing or feedback."""
    r = claim["relation"]
    kind = r["type"]
    return kind, *(r[name] for name in prior.rel.ROLES[kind])


def _diagnostics(contract: dict, expected: list[dict]) -> dict:
    """Match unordered multisets so duplicates cannot compensate for omissions."""
    predicted = list(contract["statements"].values())

    def same(field):
        return Counter(map(field, predicted)) == Counter(map(field, expected))

    def lines(rows, field):
        return Counter((field(s), line) for s in rows for line in s["evidence"])

    def force(s):
        return s["force"]

    want = Counter(map(_effect, expected))
    got = Counter(map(_effect, predicted))
    cited, supplied = lines(expected, _effect), lines(predicted, _effect)
    return {
        "expected": expected,
        "type": same(lambda s: s["relation"]["type"]),
        "force": same(force),
        "roles": same(_roles),
        "force_lines": lines(expected, force) == lines(predicted, force),
        "claims_match": want == got,
        "citations_match": cited == supplied,
        "correct_claims": (want & got).total(),
        "expected_claims": want.total(),
        "returned_claims": got.total(),
        "correct_cited": (cited & supplied).total(),
        "issues": contract["issues"],
    }


def _short(contract: dict, label: dict, reference: dict, ideal: dict) -> dict:
    """Preserve the historical score while also scoring permissions in full."""
    if set(contract["statements"]) != {"m1"}:
        raise ValueError("Short passages must preserve exactly one highlighted slot")
    expected = list(ideal["statements"].values())
    row = _diagnostics(contract, expected) | prior.single(contract, label, reference)
    row["exact"] = (
        row["match"]
        and row["claims_match"]
        and row["citations_match"]
        and contract["quantities"].keys() == ideal["quantities"].keys()
    )
    return row | {"grounding": prior.grounding(contract, reference["names"])}


def _statement(claim: dict) -> dict:
    """The original unhighlighted cohort used a flat, influence-only reference."""
    relation = claim.get("relation")
    if relation is None:
        relation = {
            "type": "influence",
            "source": claim["source"],
            "target": claim["target"],
            "delay": claim["delay"],
            "feedback": "unspecified",
        }
    return {
        "force": claim["force"],
        "evidence": [claim["evidence"]],
        "relation": relation,
    }


def independent(contract: dict, label: dict) -> dict:
    """Require all claims and the hidden inventory, counting support separately."""
    expected = [_statement(c) for c in label["claims"]]
    row = _diagnostics(contract, expected)
    hidden = sorted(
        n for n, q in contract["quantities"].items() if q["group"] == "hidden"
    )
    target = sorted(label["hidden"])
    exact = not contract["issues"] and row["claims_match"] and hidden == target
    return row | {
        "grounding": prior.grounding(contract, label["names"]),
        "expected_hidden": target,
        "hidden": hidden == target,
        "match": exact,
        "exact": exact,
        "supported": exact and row["citations_match"],
        "accepted": not contract["issues"],
        "wrong_accepted": not contract["issues"] and not exact,
    }


def _mechanism(r: dict) -> dict:
    """Translate an earlier positive reference for display and diagnostics only."""
    kind = r["kind"]
    if kind in {"path", "delayed_path", "nonlinear_feedback_memory"}:
        return {
            "type": "influence",
            "source": r["driver"],
            "target": r["endpoint"],
            "delay": "unspecified" if kind == "path" else "required",
            "feedback": "nonlinear"
            if kind == "nonlinear_feedback_memory"
            else "unspecified",
        }
    if kind == "delayed_removal":
        return {
            "type": "removal",
            "source": r["driver"],
            "stock": r["stock"],
            "rate": r["endpoint"],
            "background": r["baseline"],
            "delay": "required",
        }
    if kind == "transport_source_exchange":
        return {
            "type": "balance",
            "stock": r["endpoint"],
            "transport": True,
            "production": True,
            "exchange": True,
        }
    if kind in {"isolated_storage", "linked_storage"}:
        return {
            "type": "storage",
            "supply": r["driver"],
            "level": r["endpoint"],
            "area": r["area"],
            "threshold": r["threshold"],
            "transfer": "required" if kind == "linked_storage" else "excluded",
        }
    raise ValueError("Unrecognized earlier mechanism")


def _document(contract: dict, decision: dict, comp: dict, audit: dict) -> dict:
    """The established full-document metric also checks signs and initialization."""
    expected = [
        {"force": "required", "evidence": [], "relation": _mechanism(item)}
        for key, item in comp["label"].items()
        if key.startswith("m") and key[1:].isdigit()
    ]
    raw = _diagnostics(contract, expected)
    # The earlier benchmark audits citations by field, not by unique sentence ID.
    for k in ("citations_match", "force_lines", "correct_cited"):
        del raw[k]
    exact = comp["expanded_exact"]
    cited = audit["cited"]
    return raw | {
        "comparison": comp,
        "status": comp["status"],
        "candidate": comp["candidate"],
        "wrong_preview": comp["candidate"] and not exact,
        "preview_size": len(decision.get("construction", {}).get("shortlist", [])),
        "reason": decision.get("reason"),
        "decision_issues": decision.get("issues", []),
        "match": exact,
        "exact": exact,
        "supported": exact and bool(cited) and all(cited.values()),
        "cited": cited,
        "grounding": {},
        "correct_claims": comp["correct"],
        "expected_claims": comp["expected"],
        "returned_claims": comp["returned"],
    }


def _documents(path: Path, frozen: dict, keys: list[str]) -> tuple:
    """Run the unchanged, training-only constructor on the frozen readings."""
    support = prior._load(prior.run.old.prev.earlier.study.ROOT / "support-review.json")
    if set(support) != set(keys):
        raise ValueError("Existing paired documents must be evaluated as one cohort")
    docs = prior.compiler.documents(path, frozen)
    folder = path / "documents"
    summary = prior.previous.compare(folder, docs, support)
    comp = sealed_read(folder / "comparison.json")["tasks"]
    audit = sealed_read(folder / "citations.json")["tasks"]
    rows = {
        "documents/" + k: _document(
            frozen["tasks"]["documents/" + k],
            docs["tasks"][k]["decision"],
            comp[k],
            audit[k],
        )
        for k in keys
    }
    ref = content_hash([support, {k: r["label"] for k, r in comp.items()}])
    return rows, summary, ref


def _references(root: Path, group: str) -> tuple[dict, dict, dict]:
    """Access answer keys only after loading the sealed predictions."""
    earlier = prior.run.ROOT
    if group in SHORT:
        path = (
            prior.run.old.prev.TRANSFER
            if group == "archive"
            else prior.run.old.ROOT / "fresh"
        )
        labels = prior._load(path / "labels.json")
        reference = prior._load(earlier / "reference" / f"{group}.json")
        control = sealed_read(earlier / "control/compiled.json")["tasks"]
        return labels, reference, control
    if group not in {"blind", "novel"}:
        raise ValueError("Unknown cohort")
    folder = root if group == "novel" else earlier
    return prior._load(folder / group / "labels.json"), {}, {}


def evaluate(root: Path, arm: str, frozen: dict) -> dict:
    """Compute one deterministic score artifact for the selected case set."""
    tasks = frozen["tasks"]
    groups: dict[str, list[str]] = {}
    if not tasks:
        raise ValueError("Empty cohort")
    for k in tasks:
        group, key = k.split("/", 1)
        groups.setdefault(group, []).append(key)
    folder = root / arm
    rows, refs, summary = {}, {}, {}
    for group, keys in groups.items():
        if group == "documents":
            records, metrics, refs[group] = _documents(folder, frozen, keys)
            rows.update(records)
        else:
            labels, references, control = _references(root, group)
            if not set(keys) <= labels.keys():
                raise ValueError("Unknown case in frozen cohort")
            refs[group] = content_hash([sorted(keys), labels, references, control])
            metrics = {}
            for key in keys:
                k = group + "/" + key
                rows[k] = (
                    _short(tasks[k], labels[key], references[key], control[k])
                    if group in SHORT
                    else independent(tasks[k], labels[key])
                )
        counts = Counter()
        for key in keys:
            row = rows[group + "/" + key]
            counts.update({k: int(v) for k, v in row.items() if isinstance(v, int)})
            hits = row["grounding"]
            counts.update(total=1, names=len(hits), phrases=sum(hits.values()))
        if metrics:
            metrics["legacy_exact"] = metrics.pop("exact")
        summary[group] = metrics | dict(counts)
    return sealed_write(
        folder / "results/scores.json",
        {
            "contracts": frozen["artifact_sha256"],
            "reference": refs,
            "score_source": prior.compiler.fingerprint(
                prior, prior.compiler, prior.previous, prior.rel
            )
            | {Path(__file__).name: content_hash(Path(__file__).read_text())},
            "tasks": rows,
            "summary": summary,
        },
    )


def score(root: Path, arm: str | None = None) -> dict:
    """Require the same cases for paired comparison. Single-arm replay is optional."""
    if arm is not None and arm not in ARMS:
        raise ValueError("Unknown study arm")
    records = {
        key: sealed_read(root / key / "contracts.json")
        for key in (ARMS if arm is None else (arm,))
    }
    if len({frozenset(v["tasks"]) for v in records.values()}) != 1:
        raise ValueError("Different case sets")
    results = {k: evaluate(root, k, value) for k, value in records.items()}
    if len({content_hash(v["reference"]) for v in results.values()}) != 1:
        raise ValueError("Reference mismatch")
    return {k: v["summary"] for k, v in results.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--arm", choices=ARMS)
    args = cli.parse_args()
    print(json.dumps(score(args.root, args.arm), indent=2))
