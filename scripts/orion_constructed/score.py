"""Independent, paired assessment of one sealed collection of decisions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from scripts.orion_assessment import records as io
from scripts.orion_assessment.score import Item, summarize
from scripts.orion_exchange.score import methods, transitions

from . import receipts


def reward(row: Item) -> int:
    """Count an active response and a memory response as separate achievements."""
    active = bool(row.keep) and "N" not in row.keep and row.label != "N"
    history = row.keep == {"H"} and row.label == "H"
    return int(active) + int(history)


def _paired(left: dict, right: dict, truth: dict) -> dict:
    """Right minus left. Preserve the packet average and design-block clustering."""
    groups = defaultdict(list)
    differences = []
    for n in sorted(truth):
        delta = reward(right[n]) - reward(left[n])
        groups[truth[n]["block"]].append(delta)
        differences.append(delta)
    return {
        "transitions": transitions([(left[n], right[n]) for n in sorted(truth)]),
        "reward_delta_counts": {str(i): differences.count(i) for i in range(-2, 3)},
        "packet_mean_delta": sum(differences) / len(differences),
        "block_mean_delta": sum(sum(v) / len(v) for v in groups.values()) / len(groups),
        "blocks_improved_tied_worse": [
            sum(sign * sum(v) > 0 for v in groups.values())
            if sign
            else sum(sum(v) == 0 for v in groups.values())
            for sign in (1, 0, -1)
        ],
    }


def evaluate(truth: dict, submitted: dict) -> dict:
    """Apply identical scoring to every supplied arm, retaining every packet."""
    blocks = Counter(m["block"] for m in truth.values())
    if not blocks or not set(blocks.values()) <= {1, 2}:
        raise ValueError("Invalid blocking")
    scores, rows = {}, {}
    for arm, answers in submitted.items():
        scores[arm] = summarize(truth, answers)
        table = {
            n: Item(truth[n]["label"], frozenset(r["keep"]), r["prob"])
            for n, r in answers.items()
        }
        rows[arm] = table
        rewards = [reward(r) for r in table.values()]
        scores[arm]["reward"] = {
            "total": sum(rewards),
            "mean": sum(rewards) / len(rewards),
            "counts": [rewards.count(i) for i in range(3)],
        }
    comparisons = [
        {"left": left, "right": right, **_paired(rows[left], rows[right], truth)}
        for left, right in combinations(sorted(rows), 2)
    ]
    return {
        "packets": len(truth),
        "blocks": len(blocks),
        "methods": scores,
        "comparisons": comparisons,
    }


def score(root: Path, protocol: str, bank_sha: str, path: Path, expected: str) -> dict:
    """Verify both locks and the full methods roster before reading the truth."""
    plan = receipts.plan(root, protocol)
    index = io.public(root, plan)
    private = root / "private"
    gate = receipts.gate(protocol, plan, bank_sha)
    release_sha = io.digest(io.encode(gate))
    for stage in (private / "bank-lock.json", root / "b-release.json"):
        io.read(stage, release_sha)
    io.read(root / "b.json", plan["b"])
    raw = receipts.sealed_input(path, expected)
    if set(io.decode(raw)) != {"methods"}:
        raise ValueError("Name all methods in a single submission")
    submitted = methods(raw, index)
    lock = {**gate, "release": release_sha, "submission": expected}
    io.save(private / "submission.json", raw)
    io.save(private / "decision-lock.json", io.encode(lock))
    truth = io.read(private / "truth.json", plan["truth"])
    report = {"lock": lock, **evaluate(truth, submitted)}
    sha = io.save(root / "scored" / "summary.json", io.encode(report))
    return {
        "digest": sha,
        "packets": len(index),
        "methods": sorted(submitted),
        "lock": lock,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=receipts.ROOT)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = score(
        args.root, args.protocol, args.bank_sha256, args.submission, args.sha256
    )
    print(io.encode(result).decode().strip())


if __name__ == "__main__":
    main()
