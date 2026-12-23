"""Audited intake exception for the one sealed construction submission.

The original validator rejects class masses just above 1 from log-sum-exp.
Under PHASE_C_CONSTRUCTED_PLAN.md, record a correction before unblinding.
Retain exact original bytes and all original decisions, including raw inputs
to Brier scores. Only the schema-validation copy may cap a component within
128 binary64 epsilons of 1. Require the original unit-sum tolerance as well.

Run with the original scoring arguments, first with --preflight to freeze
the exception receipt and only then with --validation RECEIPT_SHA256.
No files in the pinned package change.
"""

from __future__ import annotations

import argparse
from math import fsum, ulp
from pathlib import Path

from scripts.orion_assessment import records as io
from scripts.orion_constructed import receipts, score

TOLERANCE = 128 * ulp(1.0)


def validate(raw: bytes, index: dict) -> tuple[dict, dict]:
    """Limit the exception to tiny upper-end overshoots. Score the raw values."""
    data = io.decode(raw)
    if set(data) != {"methods"} or not isinstance(data["methods"], dict):
        raise ValueError("Expected one named methods mapping")
    changes = {}
    for arm, rows in data["methods"].items():
        if not isinstance(rows, dict):
            raise ValueError("Invalid method")
        for name, row in rows.items():
            prob = row.get("prob") if isinstance(row, dict) else None
            if not isinstance(prob, list):
                continue  # The pinned validator checks structure below.
            if len(prob) != 3 or any(
                type(x) not in (int, float) or not 0 <= x <= 1 + TOLERANCE for x in prob
            ):
                raise ValueError("Not a floating-point endpoint excursion")
            if abs(fsum(prob) - 1) > 1e-8:
                raise ValueError("Unacceptable original sum")
            if max(prob) > 1:
                if fsum(prob) - 1 > TOLERANCE:
                    raise ValueError("Excess probability mass beyond roundoff")
                changes.setdefault(arm, {})[name] = max(prob) - 1
                row["prob"] = [min(v, 1.0) for v in prob]
    score.methods(io.encode(data), index)
    if not changes:
        raise ValueError("Use the original scoring CLI for a valid submission")
    return io.decode(raw)["methods"], changes


def run(
    root: Path,
    protocol: str,
    bank_sha: str,
    path: Path,
    expected: str,
    validation: str | None,
) -> dict:
    """Bind original receipts and a separate pre-unblinding validator receipt."""
    plan = receipts.plan(root, protocol)
    index = io.public(root, plan)
    private = root / "private"
    gate = receipts.gate(protocol, plan, bank_sha)
    release_sha = io.digest(io.encode(gate))
    for stage in (private / "bank-lock.json", root / "b-release.json"):
        io.read(stage, release_sha)
    io.read(root / "b.json", plan["b"])
    raw = receipts.sealed_input(path, expected)
    submitted, changes = validate(raw, index)
    lock = {**gate, "release": release_sha, "submission": expected}
    exception = {
        "lock": lock,
        "validator": io.digest(Path(__file__).read_bytes()),
        "validation_copy_upper_tolerance": TOLERANCE,
        "scores_use_original_bytes": True,
        "excess_by_arm_and_id": changes,
    }
    destination = root / "scored" / "roundoff.json"
    encoded = io.encode(exception)
    if validation is None:
        if not destination.exists() and (
            (private / "decision-lock.json").exists()
            or (root / "scored" / "summary.json").exists()
        ):
            raise ValueError("Cannot register an exception after scoring")
        sha = io.save(destination, encoded)
        return {
            "validation": sha,
            "counts": {k: len(v) for k, v in changes.items()},
            "maximum": max(max(v.values()) for v in changes.values()),
        }
    if io.digest(encoded) != validation:
        raise ValueError("Different validation receipt")
    io.read(destination, validation)
    io.save(private / "submission.json", raw)
    io.save(private / "decision-lock.json", io.encode(lock))
    truth = io.read(private / "truth.json", plan["truth"])
    report = {"lock": lock, **score.evaluate(truth, submitted)}
    sha = io.save(root / "scored" / "summary.json", io.encode(report))
    return {
        "digest": sha,
        "validation": validation,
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
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--validation")
    args = parser.parse_args()
    result = run(
        args.root,
        args.protocol,
        args.bank_sha256,
        args.submission,
        args.sha256,
        args.validation,
    )
    print(io.encode(result).decode().strip())


if __name__ == "__main__":
    main()
