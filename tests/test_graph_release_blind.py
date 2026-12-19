"""Synthetic controls for exact intake, full locks and immutable predictions."""

import json

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import blind
from tests.test_graph_release_construct import PROMPT, records


def test_no_read_of_design_before_lock_and_safe_repeat(tmp_path):
    root = tmp_path / "run"
    d = tmp_path / "challenge"
    p = d / "public" / "lake"
    p.mkdir(parents=True)
    r = records()
    t = p / "train.json"
    prompt = p / "proposer_prompt.txt"
    t.write_text(json.dumps({"name": "train", "rows": r[:-1]}))
    prompt.write_text(PROMPT)
    event = inputs(r[-1]) | {"trajectory_id": "train_10"}
    predict = json.dumps({"name": "predict", "rows": [event]})
    design = d / "prediction" / "lake" / "inputs.json"
    from hashlib import sha256

    meta = d / "protocol.json"
    meta.write_text(
        json.dumps(
            {
                "status": "training_only",
                "cases": {
                    "lake": {
                        "prompt_sha256": blind.digest(prompt),
                        "train_sha256": blind.digest(t),
                        "prediction_sha256": sha256(predict.encode()).hexdigest(),
                    }
                },
            }
        )
    )
    # There is no design on disk at fit time.
    blind.train(root, d, blind.digest(meta))
    assert (root / "locked.json").exists()
    design.parent.mkdir(parents=True)
    design.write_text(predict)
    receipt = blind.issue(root, d)
    assert receipt["statuses"]["lake"]["train_10"] == "forecast"
    assert blind.run(root, d, blind.digest(meta)) == receipt
    design.write_text(predict + " ")
    with pytest.raises(ValueError, match="prediction inputs"):
        blind.issue(root, d)
    with pytest.raises(ValueError, match="registered protocol"):
        blind.run(root, d, "invalid")
