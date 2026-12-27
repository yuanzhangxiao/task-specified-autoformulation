"""Compare reading methods with identical, unlabelled stimuli."""

import json

import pytest

from scripts.mechanism_scope import explicit, questions, reading
from scripts.process_evidence import clauses


@pytest.mark.parametrize("kind", list(explicit.WORLDS))
def test_translation_preserves_vote_and_input(kind):
    q = reading.Question(
        "blind",
        "secret",
        "L55",
        {"u1": "force", "y1": "position"},
        "abc",
        questions.Probe("u1", "y1", "positive_path"),
    )
    p = explicit.packet(q)
    assert p["messages"][-1] == q.message()["messages"][-1]
    assert "secret" not in json.dumps(p)
    response = {"classification": kind, "evidence": "abc"}
    record = clauses.decode({"finish": "stop", "content": json.dumps(response)}, p)
    v = explicit.translate(record)
    assert v["direct"] == response and questions.vote(q.statement, v) == kind
    assert explicit.translate(clauses.decode({"finish": "length"}, p)) == {
        "status": "unfinished"
    }
    response["classification"] = "optional"
    assert (
        clauses.decode({"finish": "stop", "content": json.dumps(response)}, p)["status"]
        == "invalid"
    )


def test_no_new_binding_claim_from_uncited_omission():
    bad = {
        "status": "parsed",
        "answer": {"classification": "forbidden", "evidence": "forged"},
    }
    assert questions.vote("entry", explicit.translate(bad)) == "ungrounded"
