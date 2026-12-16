"""Post hoc replay of unique role completion, with no further generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import role_completion as policy
from autoformalism.staged_topology import content_hash
from scripts import run_grounded_reader as run
from scripts import score_grounded_reader as study


def replay(root: Path) -> dict:
    """Link every proposed change to an immutable original answer."""
    cases, base, examples = run.load()
    earlier = sealed_read(root / "combined/interpretations.json")
    probe = sealed_read(root / "transfer-decisions.json")
    summary = sealed_read(root / "summary.json")
    if (
        summary["arms"]["combined"]["hash"] != earlier["artifact_sha256"]
        or probe["review"] != summary["plan"]
        or earlier["baseline"] != content_hash(base)
        or probe["public"] != content_hash(examples)
    ):
        raise ValueError("Changed input study")
    output = root / "completion"
    changes = {}
    reviews = {}
    tasks = {}

    def apply(key, packet, answer):
        updated, field = policy.complete(packet, answer)
        if field:
            changes[key] = {"field": field, "before": answer, "after": updated}
        return updated

    for k, (_, text, rows) in cases.items():
        data = run.clauses._context(text, rows)
        packets = run.role_evidence.questions(data, base[k]["answers"])
        reviews[k] = {
            slot: apply(f"{k}/{slot}", packets[slot], answer)
            if "relation" in packets[slot]["schema"]["properties"]
            else answer
            for slot, answer in earlier["tasks"][k]["reviews"].items()
        }
    for k, row in probe["tasks"].items():
        packet = run.transfer_packet(examples[k])
        answer = apply(k, packet, row["raw"])
        relation, issues = policy.reader.unpack(packet, answer)
        tasks[k] = {
            "raw": answer,
            "relation": relation,
            "issues": issues,
            "accepted": not issues and relation["kind"] != "unresolved",
        }
    trace = sealed_write(
        output / "changes.json",
        {
            "sources": [
                content_hash(Path(p).read_text()) for p in [__file__, policy.__file__]
            ],
            "previous": summary["artifact_sha256"],
            "transfer": probe["artifact_sha256"],
            "changes": changes,
        },
    )
    frozen = sealed_write(
        output / "transfer-decisions.json",
        {
            "review": probe["review"],
            "trace": trace["artifact_sha256"],
            "tasks": tasks,
        },
    )
    current = study.freeze(output, cases, base, reviews)
    refs = json.loads((run.earlier.study.ROOT / "support-review.json").read_text())
    labels = json.loads((run.TRANSFER / "labels.json").read_text())
    if (
        content_hash(labels) != sealed_read(root / "transfer-scores.json")["labels"]
        or content_hash(refs)
        != sealed_read(root / "combined/citations.json")["reference"]
    ):
        raise ValueError("Changed reference")
    return sealed_write(
        output / "summary.json",
        {
            "trace": trace["artifact_sha256"],
            "paired": study.compare(output, current, refs),
            "transfer": study.transfer_scores(output, frozen, labels),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    print(json.dumps(replay(cli.parse_args().root), indent=2))
