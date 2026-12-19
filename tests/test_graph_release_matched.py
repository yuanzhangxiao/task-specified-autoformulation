"""Nested policies share all train-only decisions before prediction."""

import json
from hashlib import sha256

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import matched
from tests.test_graph_release_construct import PROMPT, records


def test_locked_submission_across_arms(tmp_path):
    p = tmp_path / "public" / "study"
    p.mkdir(parents=True)
    train = records()
    pp = p / "proposer_prompt.txt"
    pp.write_text(PROMPT)
    t = p / "train.json"
    t.write_text(json.dumps({"name": "train", "rows": train[:-1]}))
    question = json.dumps(
        {"name": "predict", "rows": [inputs(train[-1]) | {"trajectory_id": "q"}]}
    )
    spec = tmp_path / "protocol.json"
    spec.write_text(
        json.dumps(
            {
                "status": "training_only",
                "cases": {
                    "study": {
                        "prompt_sha256": matched.blind.digest(pp),
                        "train_sha256": matched.blind.digest(t),
                        "prediction_sha256": sha256(question.encode()).hexdigest(),
                    }
                },
            }
        )
    )
    root = tmp_path / "audit"
    sha = matched.blind.digest(spec)
    lock = matched.freeze(root, tmp_path, sha)
    assert len(lock["decisions"]["study"]["choices"]) == 3
    q = tmp_path / "prediction" / "study" / "inputs.json"
    q.parent.mkdir(parents=True)
    q.write_text(question)
    result = matched.predict(root, tmp_path)
    assert result == matched.run(root, tmp_path, sha)
    assert len(set(result["sha256"].values())) == 1
    assert result["statuses"]["final"]["study"]["q"] == "forecast"
    (root / "first.json").write_text("{}")
    with pytest.raises(ValueError, match="Prediction changed"):
        matched.predict(root, tmp_path)


def test_abstentions_and_missing_predictions_have_distinct_status(monkeypatch):
    events = {"z": {}}

    def failure(*args):
        raise ValueError("bad")

    monkeypatch.setattr(matched.pipeline, "predict", failure)
    v, s = matched._predict({"route": "abstain"}, {}, "first", events)
    assert v["z"] is None and s["z"] == "abstained"
    v, s = matched._predict(
        {"route": "warning", "engine": "portable"}, {}, "final", events
    )
    assert v["z"] is None and s["z"] == "failed: bad"
