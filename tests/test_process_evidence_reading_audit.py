"""The second reading preserves obligations and ambiguous findings."""

import pytest

from scripts.process_evidence import interpret, reading_audit
from tests.test_process_evidence_interpret import B, claim, prior, record


def test_vote_confusion_keeps_missing_and_false_positive_separate():
    matrix = reading_audit.outcomes(
        [
            {"expected": x, "field": y}
            for x in (True, False)
            for y in ("required", "allowed", "unclear")
        ],
        "field",
    )
    assert matrix["total"] == 6 and matrix["correct"] == 2
    assert matrix["unclear_positive"] == matrix["unclear_negative"] == matrix["fp"] == 1
    with pytest.raises(ValueError):
        reading_audit.outcomes([{"field": "absent", "expected": True}], "field")


def probe(extra, relay):
    return {
        "L2": {
            "tests": [
                claim("upstream") | {"verdict": relay},
                claim("opposition") | {"verdict": "required"},
                claim("accumulation", "y1") | {"verdict": extra},
            ]
        }
    }


def grade(p, second):
    bound = interpret.bind(
        B, p, record(claim("opposition"), claim("accumulation", "y1"))
    )
    graded = [
        c | {"status": "conflict" if c["kind"] == "negative_relay" else "consistent"}
        for c in bound["strict"]
    ]
    return reading_audit.support(B, p, bound, graded, second)


def test_removal_requires_explicit_permission_and_never_erases_exclusions():
    p = prior(claim("negative_relay"))
    assert grade(p, probe("allowed", "unclear"))["conditional"] == "conflict"
    assert grade(p, probe("unclear", "allowed"))["conditional"] == "unresolved"
    assert grade(p, probe("allowed", "allowed"))["conditional"] == "consistent"
    p = prior(claim("negative_relay"), claim("exclusive_relay"))
    r = grade(p, probe("allowed", "allowed"))
    assert r["conditional"] == "conflict" and len(r["optional"]) == 1
    v = probe("unclear", "allowed")
    v["L2"]["tests"] *= 2
    with pytest.raises(ValueError, match="Duplicate"):
        grade(p, v)
