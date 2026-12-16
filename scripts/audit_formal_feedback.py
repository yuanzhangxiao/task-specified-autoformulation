"""Exploratory explicit-feedback audit on fixed decisions. No answers as input."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.public_interpretation import _enum, _object
from autoformalism.staged_topology import content_hash
from scripts import compile_formal_reader as compiler
from scripts import score_formal_reader as score

run = compiler.run
QUERY = """Read each highlighted passage with the other numbered sentences as
context. Is there a specific requirement for a NONLINEAR FEEDBACK LOOP
involving this influence? This is a question about what the author specifies,
not about whether the underlying system might be nonlinear. A link, delay,
memory, one-way response, or interaction alone does not require a nonlinear
loop. Nor does a threshold or a nonlinear function on its own.
For each item answer absent if this extra constraint is not stated, required
only if the text explicitly calls for nonlinear feedback, unclear if the text
is contradictory. For required give one exact sentence ID supporting this
specific qualification. For absent or unclear give none. Do not infer any
additional scientific requirements. Return just the requested fields."""


def question(data: dict, contract: dict) -> dict | None:
    """An independent question, hiding earlier participant and qualifier choices."""
    highlights = {
        k: v["evidence"]
        for k, v in contract["statements"].items()
        if v["relation"]["type"] == "influence"
    }
    if not highlights:
        return None
    decision = _object(
        {
            "finding": _enum(["absent", "required", "unclear"]),
            "citation": _enum(["none", *data["lines"]]),
        }
    )
    return run.lang.clauses.prior._packet(
        run.lang.HEADER + QUERY,
        {"lines": data["lines"], "highlights": highlights},
        dict.fromkeys(highlights, decision),
    )


def apply(data: dict, record: dict, reply: dict | None) -> dict:
    """A missing, invalid or contradictory review never silently relaxes a rule."""
    packet = question(data, record)
    if packet is None:
        if reply is not None:
            raise ValueError("Unexpected feedback review")
        return record
    if reply is not None:
        run.lang.clauses.prior._check(packet, reply)
    result = deepcopy(record)
    for key, row in result["statements"].items():
        r = row["relation"]
        if r["type"] != "influence":
            continue
        outcome = (reply or {}).get(key, {})
        if outcome.get("finding") == "absent" and outcome["citation"] == "none":
            r["feedback"] = "unspecified"
        elif outcome.get("finding") == "required" and outcome["citation"] != "none":
            r["feedback"] = "nonlinear"
        else:
            result["issues"].append(key + " unresolved review")
        row["feedback_review"] = outcome
    return result


def prepare(root: Path) -> tuple:
    base = sealed_read(root / "contracts.json")
    public = run.cases(root)
    raw = [
        (content_hash(q), key, q)
        for key, v in base["tasks"].items()
        if (q := question(public[key]["data"], v))
    ]
    ordered = {f"p{i:02}": (key, q) for i, (_, key, q) in enumerate(sorted(raw))}
    path = root / "feedback"
    plan = run.old.transport.prepare(
        path, {k: q for k, (_, q) in ordered.items()}, keep_order=True
    )
    index = sealed_write(
        path / "review.json",
        {
            "original": base["artifact_sha256"],
            "order": plan["ordered_sha256"],
            "source": content_hash(Path(__file__).read_text()),
            "map": {k: v[0] for k, v in ordered.items()},
        },
    )
    return base, public, index


def finish(root: Path, base: dict, public: dict, index: dict) -> dict:
    folder = root / "feedback"
    receipts = run.old.prev.earlier.study.cohort.complete(folder)
    by_key = {v: receipts.get(k) for k, v in index["map"].items()}
    decisions = {
        key: apply(public[key]["data"], v, by_key.get(key))
        for key, v in base["tasks"].items()
    }
    frozen = sealed_write(
        folder / "contracts.json",
        {"review": index["artifact_sha256"], "tasks": decisions},
    )
    docs = compiler.documents(folder, frozen)
    result = score.evaluate(root, frozen, "feedback/results")["summary"]
    support = score._load(run.old.prev.earlier.study.ROOT / "support-review.json")
    result["documents"] = score.previous.compare(folder / "documents", docs, support)
    return sealed_write(
        folder / "results/summary.json",
        {"scores": result, "contracts": frozen["artifact_sha256"]},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    base, public, index = prepare(args.root)
    print(index["artifact_sha256"], len(index["map"]))
    if args.score:
        print(json.dumps(finish(args.root, base, public, index), indent=2))
