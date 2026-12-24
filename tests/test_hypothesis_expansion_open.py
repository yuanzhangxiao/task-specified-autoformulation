"""Same public roles and cohort, no supplied loss structure in the new prompt."""

import json

import pytest

from scripts.hypothesis_expansion import loss_requests
from scripts.hypothesis_expansion import open_requests as op


def test_open_equations_share_cohort_and_context_without_giving_answer():
    role = {
        "background": "Track the mirror.",
        "driver": "speed",
        "recipient": "angle",
        "sign_of_effect": "positive",
        "recipient_quantity": "level",
    }
    spec = {"packets": {"role": {"messages": [{}, {"content": json.dumps(role)}]}}}
    claim = {
        "name": "Vibration",
        "assumption": "Finite coupling",
        "onset": "flat_tangent",
        "after": "declining",
        "doubling": "less_than_twice",
    }
    slot = {"role": "role", "claim": claim}
    slots = [slot, slot | {"claim": claim | {"after": "rising"}}, slot]
    records, jobs = op.generate(spec, slots)
    assert [q["slot"] for q in records] == [0, 2]
    assert records[0]["request"] == records[1]["request"]
    [(k, p)] = jobs["open-rate-0"]["rows"]
    assert k == records[0]["request"]
    system, user = p["messages"]
    assert user == loss_requests.packet(role, claim, "plain")["messages"][1]
    assert not any(
        s in system["content"].lower()
        for s in ["loss", "removal", "balance", "v**", "leading"]
    )
    assert p["seed"] == loss_requests.SEED and p["max_tokens"] == 4096
    role["validation_score"] = 2.3
    spec["packets"]["role"]["messages"][1]["content"] = json.dumps(role)
    with pytest.raises(ValueError, match="Unexpected fields"):
        op.generate(spec, slots)


def test_open_response_gate():
    row = {
        "choice": "propose",
        "rate": "g*x-z**2",
        "output": "z**2",
        "explanation": "Candidate",
    }
    rec = {
        "status": "responded",
        "finish": "stop",
        "content": json.dumps(row),
        "usage": {"total_tokens": 5},
        "seconds": 0.1,
    }
    assert op.parse(rec)["status"] == "proposed"
    assert op.parse(rec | {"finish": "length"})["status"] == "truncated"
    assert (
        op.parse(rec | {"content": json.dumps(row | {"choice": "decline"})})["status"]
        == "declined"
    )
    assert (
        op.parse(rec | {"content": json.dumps(row | {"debug": 0})})["status"]
        == "invalid"
    )
    assert (
        op.parse(rec | {"content": '{"choice":"decline",' + rec["content"][1:]})[
            "status"
        ]
        == "invalid"
    )
