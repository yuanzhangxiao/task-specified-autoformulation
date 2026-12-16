"""Prepare an auditable relationship review, keeping transfer labels sealed off."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import role_evidence, role_reader
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts import run_role_reader as earlier

ROOT = Path("output/grounded-reader-20261215")
TRANSFER = ROOT / "transfer"
clauses = role_evidence.clauses


def previous(cases: dict) -> dict:
    """Reconstruct the original role decisions from verified 20B receipts."""
    index, answers, bindings, _ = earlier.prepare(earlier.ROOT, cases)
    replies = earlier.study.receipts(earlier.ROOT / "roles", index)
    result = {}
    for key, (_, text, rows) in cases.items():
        a, b, notes = role_reader.refine(
            text, rows, answers[key], bindings[key], replies[key]
        )
        result[key] = {
            "answers": a,
            "bindings": b,
            "notes": notes,
            "initial": answers[key],
            "followups": replies[key],
        }
    return result


def transfer_packet(item: dict) -> dict:
    """Rebuild the public schema and never pass through extra fields."""
    groups = item["channels"]
    row = {"trajectory_id": "train_schema"}
    columns = clauses.prior.common_prompt._COLUMNS
    for group, field in columns.items():
        row[field] = dict.fromkeys(groups[group])
    data = clauses._context(item["text"], [row])
    return role_evidence.relation_packet(data, item["evidence"])


def prepare(root: Path, cases: dict, baseline: dict, challenge: dict) -> dict:
    """Order by public request alone, preserving the kind before its roles."""
    requests = []
    for key, (_, text, rows) in cases.items():
        data = clauses._context(text, rows)
        packets = role_evidence.questions(data, baseline[key]["answers"])
        for slot, packet in packets.items():
            requests.append((packet, "paired", key, slot))
    for key, item in challenge.items():
        requests.append((transfer_packet(item), "transfer", key, "relation"))
    calls, mapping = {}, {}
    for i, (packet, arm, key, slot) in enumerate(
        sorted(requests, key=lambda x: content_hash(x[0]))
    ):
        name = f"p{i:02}"
        calls[name] = packet
        mapping[name] = [arm, key, slot]
    plan = transport.prepare(root / "review", calls, keep_order=True)
    return sealed_write(
        root / "review/index.json",
        {
            "requests": plan["sha256"],
            "order": plan["ordered_sha256"],
            "baseline": content_hash(baseline),
            "map": mapping,
        },
    )


def load() -> tuple:
    cases = earlier.study.cohort.pairs(earlier.study.cohort.REWRITES)
    return cases, previous(cases), json.loads((TRANSFER / "prompts.json").read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    index = prepare(cli.parse_args().root, *load())
    print(index["artifact_sha256"], len(index["map"]))
