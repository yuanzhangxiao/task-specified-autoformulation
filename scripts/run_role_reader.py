"""Prepare an immutable third reading from verified public clause receipts."""

from __future__ import annotations

from pathlib import Path

from autoformalism.research import role_reader
from autoformalism.staged_topology import content_hash
from scripts import run_clause_reader as study

ROOT = Path("output/role-reader-20261214")


def prepare(root: Path, cases: dict, parent: Path = study.ROOT) -> tuple:
    """Reconstruct both upstream batches without using scores or annotations."""
    first = study.extract(parent, cases)
    answers = study.receipts(parent / "extract", first)
    second = study.kind_first(parent, study.resolve(parent, cases, first, answers))
    parts = study.receipts(parent / "kind-first/resolve", second)
    packets = {
        k: role_reader.questions(t, rows, answers[k], parts[k])
        for k, (_, t, rows) in cases.items()
    }
    context = content_hash([first, answers, second, parts])
    index = study._stage(root, "roles", cases, packets, context)
    return index, answers, parts, packets


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--parent", type=Path, default=study.ROOT)
    cli.add_argument("--folder", type=Path, default=study.cohort.REWRITES)
    args = cli.parse_args()
    index, _, _, batch = prepare(
        args.root, study.cohort.pairs(args.folder), args.parent
    )
    print(index["artifact_sha256"], sum(map(len, batch.values())))
    for key, questions in batch.items():
        print(key, list(questions))
