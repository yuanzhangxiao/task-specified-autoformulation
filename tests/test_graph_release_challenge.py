"""Verify complete locks and removal of event IDs before prediction."""

import json
from hashlib import sha256

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import challenge as ch
from tests.test_graph_release_construct import PROMPT, records


def test_first_submission_and_prediction_protection(tmp_path):
    packets = tmp_path / "public" / "first"
    packets.mkdir(parents=True)
    r = records()
    prompt = packets / "proposer_prompt.txt"
    prompt.write_text(PROMPT)
    train = packets / "train.json"
    train.write_text(json.dumps({"name": "train", "rows": r[:-1]}))
    question = json.dumps(
        {"name": "predict", "rows": [inputs(r[-1]) | {"trajectory_id": "train_extra"}]}
    )
    p = tmp_path / "protocol.json"
    p.write_text(
        json.dumps(
            {
                "status": "training_only",
                "cases": {
                    "first": {
                        "prompt_sha256": ch.blind.digest(prompt),
                        "train_sha256": ch.blind.digest(train),
                        "prediction_sha256": sha256(question.encode()).hexdigest(),
                    }
                },
            }
        )
    )
    root = tmp_path / "run"
    ch.freeze(root, tmp_path, ch.blind.digest(p))
    q = tmp_path / "prediction" / "first" / "inputs.json"
    q.parent.mkdir(parents=True)
    q.write_text(question)
    result = ch.predict(root, tmp_path)
    assert result["statuses"]["first"]["train_extra"] == "forecast"
    assert result == ch.run(root, tmp_path, ch.blind.digest(p))
    q.write_text(question + " ")
    with pytest.raises(ValueError, match="prediction inputs"):
        ch.predict(root, tmp_path)
    with pytest.raises(ValueError, match="Unregistered"):
        ch.run(root, tmp_path, "wrong")
