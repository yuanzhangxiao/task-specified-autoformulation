"""Blinded one-submission scorer. Uses only the receipts and Python stdlib."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import fsum
from pathlib import Path

from . import records as io


def validate(submission: dict, index: dict) -> None:
    """Validate every record before reading any hidden answers."""
    if set(submission) != set(index) or not index:
        raise ValueError("Submission roster does not match the full manifest")
    for entry in submission.values():
        if (
            not isinstance(entry, dict)
            or set(entry) != {"keep", "prob", "reason"}
            or not isinstance(entry["reason"], str)
        ):
            raise ValueError("Invalid statement schema")
        keep = entry["keep"]
        if (
            not isinstance(keep, list)
            or any(k not in io.CLASSES for k in keep)
            or len(set(keep)) != len(keep)
        ):
            raise ValueError("Invalid surviving set")
        p = entry["prob"]
        if p is not None and (
            not isinstance(p, list)
            or len(p) != 3
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in p)
            or abs(fsum(p) - 1) > 1e-8
        ):
            raise ValueError("Invalid class probability")


@dataclass(frozen=True)
class Item:
    label: str
    keep: frozenset[str]
    prob: list[float] | None


def _rate(flags) -> dict:
    values = list(flags)
    n, hits = len(values), sum(map(bool, values))
    return {"count": hits, "total": n, "rate": hits / n if n else None}


def _mean(values) -> float | None:
    values = list(values)
    return fsum(values) / len(values) if values else None


def _clause(items: list[Item], allowed: frozenset[str]) -> dict:
    """A contradiction never counts as positive evidence on either side."""
    inside = [r for r in items if r.label in allowed]
    outside = [r for r in items if r.label not in allowed]

    def challenges(rows):
        return _rate(r.keep and r.keep.isdisjoint(allowed) for r in rows)

    def supports(rows):
        return _rate(r.keep and r.keep <= allowed for r in rows)

    positions = [i for i, k in enumerate(io.CLASSES) if k in allowed]
    return {
        "support": supports(items),
        "challenge": challenges(items),
        "unresolved": _rate(r.keep & allowed and r.keep - allowed for r in items),
        "inconsistent": _rate(not r.keep for r in items),
        "wrongful_challenge": challenges(inside),
        "challenge_power": challenges(outside),
        "wrongful_support": supports(outside),
        "support_power": supports(inside),
        "binary_brier_issued": _mean(
            (fsum(r.prob[i] for i in positions) - (r.label in allowed)) ** 2
            for r in items
            if r.prob is not None
        ),
    }


def metrics(items: list[Item]) -> dict:
    """All descriptive statistics use one vote per packet in this group."""
    clauses = {
        "".join(labels): _clause(items, frozenset(labels))
        for size in (1, 2)
        for labels in combinations(io.CLASSES, size)
    }
    return {
        "packets": len(items),
        "inclusion": _rate(r.label in r.keep for r in items),
        "mean_set_size": _mean(len(r.keep) for r in items),
        "size_counts": [sum(len(r.keep) == k for r in items) for k in range(4)],
        "empty": _rate(not r.keep for r in items),
        "ambiguous": _rate(len(r.keep) >= 2 for r in items),
        "singleton": _rate(len(r.keep) == 1 for r in items),
        "correct_given_singleton": _rate(
            r.label in r.keep for r in items if len(r.keep) == 1
        ),
        "false_ban_power": clauses["N"]["challenge_power"],
        "false_ban_power_with_inclusion": _rate(
            r.label in r.keep and "N" not in r.keep for r in items if r.label != "N"
        ),
        "wrongful_ban_challenge": clauses["N"]["wrongful_challenge"],
        "memory_power": clauses["H"]["support_power"],
        "false_memory": clauses["H"]["wrongful_support"],
        "issued": _rate(r.prob is not None for r in items),
        "withheld": _rate(r.prob is None for r in items),
        "brier_issued": _mean(
            fsum(
                (v - (k == r.label)) ** 2
                for k, v in zip(io.CLASSES, r.prob, strict=True)
            )
            for r in items
            if r.prob is not None
        ),
        "clauses": clauses,
    }


def summarize(truth: dict, submission: dict) -> dict:
    """Group by preregistered metadata without disclosing per-packet answers."""
    if set(truth) != set(submission):
        raise ValueError("Answer key mismatch")
    rows, pairs = {}, defaultdict(list)
    for name in sorted(truth):
        meta, record = truth[name], submission[name]
        if meta["label"] not in io.CLASSES:
            raise ValueError("Invalid true class")
        item = Item(meta["label"], frozenset(record["keep"]), record["prob"])
        rows[name] = item
        if meta["pair"] is not None:
            pairs[meta["pair"]].append(item)
    result = {"all": metrics(list(rows.values()))}
    for field in ("label", "family", "support", "stratum"):
        groups = defaultdict(list)
        for name, row in rows.items():
            groups[truth[name][field]].append(row)
        result["by_" + field] = {key: metrics(values) for key, values in groups.items()}
    packet_flags, pair_flags = [], []
    for paired in pairs.values():
        labels = {r.label for r in paired}
        if len(labels) != 2 or len(paired) != 2:
            raise ValueError("Malformed pair")
        flags = [labels <= row.keep for row in paired]
        packet_flags.extend(flags)
        pair_flags.append(all(flags))
    result["indistinguishable"] = {
        "both_labels_per_packet": _rate(packet_flags),
        "both_labels_on_both_members": _rate(pair_flags),
    }
    return result


def score(root: Path, path: Path, expected: str, protocol: str) -> dict:
    """Bind the complete submission before consulting the registered truth."""
    plan = io.protocol(root, protocol)
    index = io.public(root, plan)
    raw = path.read_bytes()
    if path.is_symlink() or io.digest(raw) != expected:
        raise ValueError("Submission digest mismatch")
    submission = io.decode(raw)
    validate(submission, index)
    private = root / "private"
    lock = {"protocol": protocol, "manifest": plan["manifest"], "submission": expected}
    io.save(private / "submission.json", raw)
    io.save(private / "lock.json", io.encode(lock))
    truth = io.read(private / "truth.json", plan["truth"])
    summary = {"lock": lock, **summarize(truth, submission)}
    sha = io.save(root / "scored" / "summary.json", io.encode(summary))
    return {"digest": sha, "packets": len(index), "lock": lock}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=io.DEFAULT)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = score(args.root, args.submission, args.sha256, args.protocol)
    print(io.encode(result).decode().strip())


if __name__ == "__main__":
    main()
