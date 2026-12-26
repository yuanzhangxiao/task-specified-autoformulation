"""Exercise public interpretation without real scientific tasks or provider calls."""

import json
from dataclasses import replace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.hypothesis_selection import campaign, readings
from scripts.latent_hybrid import worker
from tests.test_feedback_paths_campaign import brief

SAMPLE = replace(brief(), text="A force goes through a spring.\nNo other route.")


def ballot(form, route="only_via", sign="none", line="L1"):
    ans = {}
    for key, (s, _) in readings.pairs(SAMPLE, form).items():
        if form == "routes":
            ans[key] = {
                "relay": {
                    "mode": route if s == "u1" else "none",
                    "relay_sign": sign if s == "u1" else "none",
                    "citation": line if s == "u1" else "none",
                },
                "direct": {"sign": "none", "citation": "none"},
                "compensation": "none",
                "limited_production": "none",
            }
        else:
            ans[key] = {
                "feedback": {"sign": "none", "citation": "none"},
                "shared_loss": "none",
            }
    return {"decisions": ans, "uncovered": []}


def fake_call(_endpoint, body):
    spec = json.loads(body["messages"][1]["content"])
    assert set(spec) == {"aliases", "public_lines", "answer_for"}
    assert "delayed_path" not in json.dumps(spec)
    form = body["response_format"]["json_schema"]["name"]
    return {
        "model": body["model"],
        "usage": {"total_tokens": 42},
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(ballot(form))}}
        ],
    }


def test_stage_and_resume_public_checklists(tmp_path):
    cohort = {"any": SAMPLE}
    pin, entries, _ = campaign.stage(tmp_path, cohort)
    assert len(entries) == 6
    with delivery.use_adapter():
        worker.run(tmp_path / "jobs/public", "http://127.0.0.1:1234", fake_call)
        worker.run(tmp_path / "jobs/public", "http://127.0.0.1:1234", None)
    result = campaign.collect(tmp_path, cohort, pin)
    assert campaign.collect(tmp_path, cohort, pin) == result
    book = ids.read(tmp_path / "readings.json", result)
    (claim,) = book["consensus"]["any"]["claims"]
    assert claim["kind"] == "exclusive_relay"
    assert claim["quote"] == SAMPLE.text.splitlines()[0]
    assert claim["seeds"] == list(readings.SEEDS)
    with pytest.raises(ValueError, match="Changed"):
        campaign.collect(tmp_path, cohort, "0" * 64)


def votes(*options):
    return [
        {
            "form": form,
            "seed": seed,
            "answer": ballot(form, **kwargs),
            "status": "parsed",
        }
        for form in readings.KINDS
        for seed, kwargs in zip(readings.SEEDS, options, strict=True)
    ]


def test_no_strengthening_or_duplicate_voting():
    v = votes({}, {"route": "via"}, {"line": "L2"})
    result = readings.agreement(SAMPLE, v)
    assert [c["kind"] for c in result["claims"]] == ["hidden_relay"]
    assert ["u1", "y1", "exclusive_relay"] in result["minority"]
    with pytest.raises(ValueError, match="Repeated"):
        readings.agreement(SAMPLE, [*v, v[0]])
    with pytest.raises(ValueError, match="Incomplete"):
        readings.agreement(SAMPLE, v[:-1])
    v = votes({"line": "none"}, {"line": "none"}, {})
    result = readings.agreement(SAMPLE, v)
    assert not result["claims"] and result["missing"]
    v = votes({"sign": "negative"}, {"sign": "negative"}, {"sign": "positive"})
    assert [c["kind"] for c in readings.agreement(SAMPLE, v)["claims"]] == [
        "exclusive_relay",
        "negative_relay",
    ]


def test_cannot_invent_citations_or_unknown_fields():
    for text in (None, "[]", '{"a":1,"a":2}', json.dumps(ballot("routes", line="L9"))):
        row = {"finish": "stop", "content": text}
        assert readings.decode(row, SAMPLE, "routes")["status"] != "parsed"
    assert (
        readings.decode({"finish": "length"}, SAMPLE, "routes")["status"]
        == "unfinished"
    )
    with pytest.raises(ValueError, match="form"):
        readings.packet(SAMPLE, "unknown")
