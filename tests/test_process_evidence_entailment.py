"""Validate citation checks, experimental controls and cached-only collection."""

import json
from dataclasses import replace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.process_evidence import campaign, clauses, entailment
from tests.test_feedback_paths_campaign import brief
from tests.test_process_evidence_campaign import serve


def critique(citation, mode="required"):
    verdict = {"verdict": mode, "evidence": citation}
    other = {"verdict": "allowed", "evidence": ""}
    return {
        "y1": {
            "shared_loss": verdict,
            "accumulation": other,
            "supplied": {
                "u1": {"opposition": other, "upstream": other, "adaptation": other}
            },
        }
    }


def test_invented_citation_is_never_positive_support():
    rows = [
        {"status": "parsed", "seed": s, "answer": critique("loss")}
        for s in clauses.SEEDS
    ]

    def result():
        return next(
            r
            for r in entailment.majority("one loss", rows)
            if r["kind"] == "shared_loss"
        )

    assert result()["verdict"] == "required"
    rows[0]["answer"] = critique("loss of water")
    rows[1]["answer"] = critique("")
    assert result()["verdict"] == "unclear"
    rows[1]["seed"] = rows[2]["seed"]
    with pytest.raises(ValueError, match="distinct"):
        result()


def fake(url, body):
    if entailment.INSTRUCTIONS not in body["messages"][0]["content"]:
        return serve(url, body)
    query = json.loads(body["messages"][1]["content"])
    assert set(query) == {"aliases", "statement"}
    ans = critique(query["statement"])
    if "u2" in query["aliases"]:
        v = ans["y1"]["supplied"]
        v["u2"] = v["u1"]
    return {
        "model": body["model"],
        "usage": {"total_tokens": 35},
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(ans)}}],
    }


def test_cached_contrast_protocol_does_not_expose_answer_key(tmp_path):
    b = replace(brief(), text="A. Task\n- A flywheel\nB. Other\n- private")
    roster = {"a": b, "b": b}
    public, _, _ = campaign.stage(tmp_path, roster)
    pin, mapping, _ = entailment.stage(tmp_path, roster)
    assert len(mapping) == 3 * (1 + len(campaign.CONTROLS) + 2 * len(entailment.FRESH))
    with delivery.use_adapter():
        for folder in ("public", "challenge"):
            worker.run(tmp_path / "jobs" / folder, "http://127.0.0.1:1234", fake)
    key = campaign.collect(tmp_path, roster, public)
    result = entailment.collect(tmp_path, roster, pin, key)
    out = ids.read(tmp_path / "entailment.json", result)
    assert out["tasks"]["a"] == out["tasks"]["b"]
    assert len(out["controls"]) == 24
    assert result == entailment.collect(tmp_path, roster, pin, key)
    with pytest.raises(ValueError, match="Changed"):
        entailment.collect(tmp_path, roster, pin, "bad")
