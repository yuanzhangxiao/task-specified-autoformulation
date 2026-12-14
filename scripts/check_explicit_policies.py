"""Freeze policy rules, then test unseen standalone instructions without a model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import explicit_policies
from autoformalism.staged_topology import content_hash


def score(root: Path, checks: Path) -> dict:
    """Separate erroneous assertions from missed instructions."""
    lock = sealed_write(
        root / "rules.json",
        {
            "sha256": hashlib.sha256(
                Path(explicit_policies.__file__).read_bytes()
            ).hexdigest(),
            "cases_sha256": hashlib.sha256(checks.read_bytes()).hexdigest(),
        },
    )
    cases = json.loads(checks.read_text())["cases"]
    results = {}
    for case in cases:
        evidence = explicit_policies.facts(
            case["text"], case["targets"], case["external_inputs"]
        )
        predicted = {k: row["value"] for k, row in evidence.items()}
        expected = {}
        for key, obj in case["expected"].items():
            if isinstance(obj, dict):
                expected.update({f"{key}.{n}": v for n, v in obj.items()})
            else:
                expected[key] = obj
        if case["id"] in results or not expected:
            raise ValueError("Duplicate case or missing labels")
        fields = {
            k: {"expected": v, "found": predicted.get(k, "unspecified")}
            for k, v in expected.items()
        }
        results[case["id"]] = {
            "fields": fields,
            "evidence": evidence,
            "exact": all(v["expected"] == v["found"] for v in fields.values()),
        }
    rows = [v for case in results.values() for v in case["fields"].values()]
    positive = [v for v in rows if v["expected"] != "unspecified"]
    negative = [v for v in rows if v["expected"] == "unspecified"]
    return sealed_write(
        root / "transfer.json",
        {
            "lock": lock["artifact_sha256"],
            "cohort": content_hash(cases),
            "cases": results,
            "metrics": {
                "complete": [sum(v["exact"] for v in results.values()), len(cases)],
                "explicit_correct": [
                    sum(v["expected"] == v["found"] for v in positive),
                    len(positive),
                ],
                "false_assertions": [
                    sum(v["found"] != "unspecified" for v in negative),
                    len(negative),
                ],
                "wrong_direction": sum(
                    v["found"] not in ("unspecified", v["expected"]) for v in positive
                ),
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(score(args.root, args.checks)["metrics"])
