"""One immutable submission, assessed by scientific class and noise condition."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scripts.orion_assessment import records as io
from scripts.orion_assessment.score import Item, metrics, validate

from . import receipts


def methods(raw: bytes, index: dict) -> dict:
    """Validate all methods on the entire roster before accessing the truth."""
    data = io.decode(raw)
    group = data["methods"] if set(data) == {"methods"} else {"single": data}
    if not isinstance(group, dict) or not group:
        raise ValueError("Expected complete methods")
    for name, rows in group.items():
        if not re.fullmatch("[A-Za-z0-9_-]+", name) or not isinstance(rows, dict):
            raise ValueError("Invalid method")
        validate(rows, index)
    return group


def _flags(item: Item) -> dict[str, bool]:
    active = bool(item.keep) and "N" not in item.keep
    memory = item.keep == {"H"}
    result = {"inclusion": item.label in item.keep}
    if item.label == "N":
        result["wrongful_ban_challenge"] = active
    else:
        result["false_ban_power"] = active
        result["false_ban_power_with_inclusion"] = active and result["inclusion"]
    result["memory_power" if item.label == "H" else "false_memory"] = memory
    return result


def transitions(pairs: list[tuple[Item, Item]]) -> dict:
    """Paired false-to-true and true-to-false counts, including unchanged decisions."""
    names = (
        "inclusion",
        "wrongful_ban_challenge",
        "false_ban_power",
        "false_ban_power_with_inclusion",
        "memory_power",
        "false_memory",
    )
    out = {
        field: dict.fromkeys(("both", "left_only", "right_only", "neither", "total"), 0)
        for field in names
    }
    for left, right in pairs:
        if left.label != right.label:
            raise ValueError("Different truths in paired comparison")
        after = _flags(right)
        for field, flag in _flags(left).items():
            key = (("neither", "right_only"), ("left_only", "both"))[flag][after[field]]
            out[field][key] += 1
            out[field]["total"] += 1
    return out


def _groups(truth: dict) -> tuple[dict, dict]:
    groups, blocks = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for name, meta in truth.items():
        block, law = meta["block"], meta["noise"]
        if law in blocks[block] or meta["label"] not in io.CLASSES:
            raise ValueError("Duplicate design or invalid class")
        blocks[block][law] = name
        for field in ("noise", "stratum", "label", "family"):
            groups[field][meta[field]].append(name)
        groups["assumption"][
            "exchangeable" if meta["exchangeable"] else "violation"
        ].append(name)
        for field in ("label", "stratum"):
            groups["noise_" + field][law + "/" + meta[field]].append(name)
    for block in blocks.values():
        if (
            "iid" not in block
            or set(block) != set(groups["noise"])
            or len(
                {
                    (truth[n]["label"], truth[n]["stratum"], truth[n]["family"])
                    for n in block.values()
                }
            )
            != 1
        ):
            raise ValueError("Incomplete or unmatched block")
    return groups, blocks


def summarize(truth: dict, entries: dict) -> dict:
    """Apply the same packet scores to every arm, without choosing among them."""
    groups, blocks = _groups(truth)
    rows = {}
    results = {}
    for method, submitted in entries.items():
        if set(truth) != set(submitted):
            raise ValueError("Different truth roster")
        current = {
            n: Item(truth[n]["label"], frozenset(r["keep"]), r["prob"])
            for n, r in submitted.items()
        }
        rows[method] = current
        result = {"all": metrics(list(current.values()))}
        for field, levels in groups.items():
            result["by_" + field] = {
                level: metrics([current[n] for n in ids])
                for level, ids in levels.items()
            }
        result["iid_to_noise"] = {
            law: transitions(
                [(current[b["iid"]], current[b[law]]) for b in blocks.values()]
            )
            for law in groups["noise"]
            if law != "iid"
        }
        results[method] = result
    comparisons = []
    for left, right in combinations(sorted(rows), 2):
        comparisons.append(
            {
                "left": left,
                "right": right,
                "by_noise": {
                    law: transitions([(rows[left][n], rows[right][n]) for n in ids])
                    for law, ids in groups["noise"].items()
                },
            }
        )
    return {
        "packets": len(truth),
        "blocks": len(blocks),
        "methods": results,
        "comparisons": comparisons,
    }


def score(root: Path, path: Path, expected: str, protocol: str) -> dict:
    plan = receipts.protocol(root, protocol)
    index = io.public(root, plan)
    raw = path.read_bytes()
    if path.is_symlink() or io.digest(raw) != expected:
        raise ValueError("Submission digest mismatch")
    submissions = methods(raw, index)
    lock = {"protocol": protocol, "manifest": plan["manifest"], "submission": expected}
    private = root / "private"
    io.save(private / "submission.json", raw)
    io.save(private / "lock.json", io.encode(lock))
    truth = io.read(private / "truth.json", plan["truth"])
    report = {"lock": lock, **summarize(truth, submissions)}
    sha = io.save(root / "scored" / "summary.json", io.encode(report))
    return {
        "digest": sha,
        "packets": len(index),
        "methods": sorted(submissions),
        "lock": lock,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=receipts.DEFAULT)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(
        io.encode(score(args.root, args.submission, args.sha256, args.protocol))
        .decode()
        .strip()
    )


if __name__ == "__main__":
    main()
