"""A single prospectively chosen claim drives each registered assessment."""

import json

import pytest

from scripts.graph_release import projection_study as ps
from scripts.graph_release import statement_transfer as t
from tests.registered_transfer import registered
from tests.test_graph_release_adjudicate import cohort


def test_registered_study_rejects_a_changed_library(monkeypatch):
    pinned = "46720e359ec08c4d859cbf3c4ee45fd38660c09ae124e24494b9f5a732d1cad5"
    assert pinned == t.FROZEN
    current = t.frozen.implementation()
    if t.content_hash(current) != pinned:
        with pytest.raises(ValueError, match="Frozen evaluator changed"):
            t.identity()
    monkeypatch.setattr(t.frozen, "implementation", lambda: current | {"extra": 1})
    with pytest.raises(ValueError, match="Frozen evaluator changed"):
        t.identity()


def test_scientific_recommendation_has_precedence_over_deployment_action():
    c, x, b, m = cohort()
    for rule in ("gaussian", "paired"):
        item = {
            "action": "other",
            "evidence": t.adjudicate.evaluate(c, x + b, b, m, rule),
            "artifact_sha256": "locked",
        }
        info = {"rule": rule, "claim": "y/forbidden_u"}
        decision = t.entry(item, info)
        assert decision["challenge"] and decision["action"] == "review_prohibition"
        if rule == "gaussian":
            assert 0 <= decision["posterior_named"] < 0.001
            assert decision["lower"] <= decision["upper"]
        else:
            assert (
                decision["posterior_named"]
                is decision["lower"]
                is decision["upper"]
                is None
            )
        with pytest.raises(ValueError, match="Wrong evidence"):
            t.entry(item, info | {"rule": "other"})
        item["evidence"] = {"status": "unresolved"}
        assert not t.entry(item, info)["challenge"]


def test_lock_prevents_losses_replacements_and_changed_claims(tmp_path):
    p = tmp_path / "public" / "s"
    p.mkdir(parents=True)
    x, b = ps.generate(ps.CASES["strong"], 0)
    (p / "proposer_prompt.txt").write_text(ps.PROMPT)
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": x + b}))
    info = {
        "rule": "gaussian",
        "claim": "y/forbidden_u",
        "prompt_sha256": t.blind.digest(p / "proposer_prompt.txt"),
        "train_sha256": t.blind.digest(p / "train.json"),
    }
    file = tmp_path / "protocol.json"
    file.write_text(json.dumps({"status": "training_only", "cases": {"s": info}}))
    out = tmp_path / "answers"
    sig = t.blind.digest(file)
    r = registered(t, out, tmp_path, sig)
    assert r["sha256"] == t.blind.digest(out / "statements.json")
    assert (
        json.loads((out / "statements.json").read_text())["s"]["status"] == "assessed"
    )
    assert registered(t, out, tmp_path, sig, workers=2) == r
    (out / "statements.json").write_text("{}")
    registered(t, out, tmp_path, sig, error="Submission differs")
    info["claim"] = "y/forbidden_v"
    file.write_text(json.dumps({"status": "training_only", "cases": {"s": info}}))
    with pytest.raises(ValueError, match="Different spec"):
        t.registry(tmp_path, sig)
    with pytest.raises(ValueError, match="one named"):
        t.registry(tmp_path, t.blind.digest(file))
