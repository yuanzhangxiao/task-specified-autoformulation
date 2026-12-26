"""Public sentence experiments must be independent of fitting and of answer keys."""

import json
from dataclasses import replace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.process_evidence import campaign, clauses
from tests.test_feedback_paths_campaign import brief


def answer(name="flywheel", effect="loss", upstream="no"):
    return {
        "y1": {
            "internal": name,
            "process": {
                "output": "loss",
                "internal": effect,
                "depends_on_internal": "yes",
            },
            "accumulation": "yes",
            "supplied": {
                "u1": {"return": "no", "upstream": upstream, "opposition": "yes"}
            },
        }
    }


def serve(url, body):
    inp = json.loads(body["messages"][1]["content"])
    assert set(inp) == {"aliases", "statement"}
    assert "oracle" not in str(body) and "expected" not in str(inp)
    vote = answer()
    if "u2" in inp["aliases"]:
        x = vote["y1"]["supplied"]
        x["u2"] = dict.fromkeys(x["u1"], "no")
    return {
        "model": body["model"],
        "usage": {"total_tokens": 32},
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(vote)}}
        ],
    }


def test_stage_collect_duplicate_reuse_and_grounding(tmp_path):
    b = replace(brief(), text="A. Goals\n- an internal flywheel\nB. Metadata\n- oracle")
    roster = {"q": b, "r": b, "s": brief()}
    pin, m, _ = campaign.stage(tmp_path, roster)
    assert len(m) == (len(campaign.CONTROLS) + 1) * 3
    with delivery.use_adapter():
        worker.run(tmp_path / "jobs/public", "http://127.0.0.1:1234", serve)
        worker.run(tmp_path / "jobs/public", "http://127.0.0.1:1234", None)
    out = campaign.collect(tmp_path, roster, pin)
    assert out == campaign.collect(tmp_path, roster, pin)
    record = ids.read(tmp_path / "processes.json", out)
    assert len(record["controls"]) == 12
    result = record["readings"]
    assert result["q"] == result["r"] and result["s"] == {}
    assert "shared_loss" in {v["kind"] for v in result["q"]["L2"]["claims"]}
    with pytest.raises(ValueError, match="Changed"):
        campaign.collect(tmp_path, roster, "wrong")


def test_same_process_joint_votes_and_abstention():
    text = "A flywheel is driven by a spring."

    def record(i, **kw):
        return {"seed": clauses.SEEDS[i], "status": "parsed", "answer": answer(**kw)}

    rows = [
        record(0),
        record(1, effect="unknown", upstream="yes"),
        record(2, name="not in quote"),
    ]
    result = clauses.agree(text, rows)
    assert {x["kind"] for x in result["claims"]} == {"opposition", "accumulation"}
    assert {x["kind"] for x in result["minority"]} == {
        "upstream",
        "driver_unspecified_opposition",
        "shared_loss",
    }
    assert result["ungrounded"] == [[clauses.SEEDS[2], "y1"]]
    with pytest.raises(ValueError, match="exactly"):
        clauses.agree(text, [*rows[:-1], rows[0]])


def test_reject_duplicate_fields_and_untrusted_prose():
    req = clauses.packet({"y1": "a", "u1": "b"}, "A flywheel is driven by a spring.")
    for txt in (
        '{"a":1,"a":2}',
        "__import__('os')",
        json.dumps(answer() | {"x": False}),
        "{}",
        None,
    ):
        assert (
            clauses.decode({"finish": "stop", "content": txt}, req)["status"]
            != "parsed"
        )
    assert clauses.decode({"finish": "length"}, req) == {"status": "unfinished"}
    with pytest.raises(ValueError):
        clauses.packet({"u1": "a"}, "a")
