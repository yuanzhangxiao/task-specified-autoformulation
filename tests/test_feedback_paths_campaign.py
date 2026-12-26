"""Check public-only inference and evidence handling on an invented task."""

import json

import pytest

from scripts.feedback_paths import campaign, questions
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from tests.test_rivals_grammar import problem

QUOTE = "The actuator drives the piston only through an internal relay."
CLAIM = {"kind": "exclusive_relay", "source": "u1", "target": "y1", "quote": QUOTE}


def brief():
    return Brief(
        QUOTE,
        problem(
            ["drive"],
            ["position"],
            [{"source": "drive", "target": "position", "kind": "delayed_path"}],
            ["load"],
        ),
    )


def exchange(_url, body):
    data = json.loads(body["messages"][1]["content"])
    assert "position" in data["aliases"].values()
    assert "y1" in data["aliases"] and data["aliases"]["u2"] == "load"
    assert "slot123" not in str(body)
    assert "targets" not in str(data)
    ans = {"claims": [CLAIM, CLAIM]}
    if body["seed"] in questions.SKETCHES:
        assert data["required_supplied"] == ["u1"]
        ans = {
            "hidden": [{"initial": "zero", "role": "relay"}],
            "hypothesis": "relay <b>force</b>",
            "processes": [
                {
                    "to": t,
                    "sign": "+",
                    "shape": "level",
                    "a": s,
                    "b": "one",
                    "c": "one",
                    "also": "none",
                }
                for s, t in (("u1", "z1"), ("z1", "y1"))
            ],
        }
    return {
        "model": body["model"],
        "usage": {"total_tokens": 32},
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(ans)}}],
    }


def test_public_job_is_resumable_and_claims_are_separate(tmp_path):
    roster = {"slot123": brief()}
    pin, _, _ = campaign.stage(tmp_path, roster)
    with delivery.use_adapter():
        worker.run(tmp_path / "jobs/public", "http://127.0.0.1:7777", exchange)
        worker.run(tmp_path / "jobs/public", "http://127.0.0.1:7777", None)
    digest = campaign.collect(tmp_path, roster, pin)
    assert campaign.collect(tmp_path, roster, pin) == digest
    book = ids.read(tmp_path / "proposals.json", digest)
    assert len(book["records"]["slot123"]) == 7
    assert book["claims"]["slot123"] == [CLAIM | {"seeds": [271, 379, 461]}]
    with pytest.raises(ValueError, match="pin"):
        campaign.collect(tmp_path, roster, "0" * 64)
    with pytest.raises(ValueError, match="Duplicate"):
        campaign.stage(tmp_path, roster | {"other": brief()})


def test_abstain_on_ungrounded_or_malformed_text():
    def rec(seed, quote):
        claim = CLAIM | {"quote": quote}
        return {"seed": seed, "status": "parsed", "answer": {"claims": [claim] * 3}}

    assert not campaign.agreed(brief(), [rec(271, QUOTE), rec(379, QUOTE + "x")])
    assert not campaign.agreed(brief(), [rec(271, QUOTE), rec(271, QUOTE)])
    for raw in ('{"claims":[],"claims":[]}', "{}", "open()", "[]", "null", None):
        receipt = {"finish": "stop", "content": raw}
        assert campaign.decode(receipt, brief(), 271)["status"] != "parsed"
    assert campaign.decode({"finish": "length"}, brief(), 271)["status"] == "unfinished"
    with pytest.raises(ValueError, match="Unregistered"):
        questions.packet(brief(), 0)
