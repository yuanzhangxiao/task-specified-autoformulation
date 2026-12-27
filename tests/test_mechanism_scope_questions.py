"""The meaning of a vote must be independent of the property and system."""

import json

import pytest

from scripts.mechanism_scope import questions as q
from scripts.process_evidence.clauses import decode

TEXT = "A hidden container may hold material."
NAMES = {"u1": "pump", "y1": "amount"}


def answer(without="yes", include="yes", evidence=TEXT, explicit="no"):
    return {
        "without": without,
        "with": include,
        "explicit_permission": explicit,
        "reason": "test",
        "evidence": evidence,
    }


def votes(*args):
    return [
        {"seed": seed, "answer": a, "status": "parsed"}
        for seed, a in zip(q.SEEDS, args, strict=True)
    ]


def test_logic():
    yes = answer("no")
    no = answer(include="no")
    free = answer(explicit="yes")
    blank = answer(evidence="")
    for v, status in [
        (yes, "required"),
        (no, "forbidden"),
        (free, "permitted"),
        (blank, "unstated"),
    ]:
        assert q.consensus(TEXT, votes(v, v, blank))["status"] == status
    assert q.consensus(TEXT, votes(yes, yes, no))["status"] == "inconsistent"
    assert q.consensus(TEXT, votes(yes, free, blank))["status"] == "optional"
    assert (
        q.consensus(TEXT, votes(yes, answer("no", "no"), blank))["status"] == "unclear"
    )


def test_untrusted():
    r = votes(answer("no", evidence="invented"), answer("no", evidence=" "), answer())
    assert q.consensus(TEXT, r)["status"] == "unclear"
    with pytest.raises(ValueError):
        q.consensus(TEXT, [r[0]] * 3)
    for k in q.LANGUAGE:
        probe = q.Probe("y1" if k in q.LOCAL else "u1", "y1", k)
        question = q.packet(NAMES, TEXT, probe)
        assert "statement" in question["messages"][1]["content"]
        assert (
            decode({"finish": "stop", "content": json.dumps(answer())}, question)[
                "status"
            ]
            == "parsed"
        )
        assert (
            decode(
                {
                    "finish": "stop",
                    "content": json.dumps(answer() | {"injection": True}),
                },
                question,
            )["status"]
            == "invalid"
        )
    for probe in (
        q.Probe("u1", "u1", "upstream"),
        q.Probe("u1", "y1", "accumulation"),
        q.Probe("u1", "y1", "other"),
    ):
        with pytest.raises(ValueError):
            q.packet(NAMES, TEXT, probe)
