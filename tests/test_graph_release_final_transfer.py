"""Lock outcomes before opening any public prediction designs."""

import json
from hashlib import sha256

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import final_transfer as ft
from tests.test_graph_release_construct import PROMPT, records


def test_heldout_inputs_need_complete_lock_and_no_post_start_values(tmp_path):
    root = tmp_path / "trial"
    root.mkdir()
    d = tmp_path / "panel"
    packets = {}
    questions = {}
    for i, key in enumerate(("a", "b")):
        p = d / "public" / key
        p.mkdir(parents=True)
        r = records()
        (p / "train.json").write_text(json.dumps({"name": "train", "rows": r[:-1]}))
        (p / "proposer_prompt.txt").write_text(PROMPT + (" Impossible." if i else ""))
        questions[key] = json.dumps(
            {"name": "predict", "rows": [inputs(r[-1]) | {"trajectory_id": "new"}]}
        )
        packets[key] = {
            "train_sha256": ft.blind.digest(p / "train.json"),
            "prompt_sha256": ft.blind.digest(p / "proposer_prompt.txt"),
            "prediction_sha256": sha256(questions[key].encode()).hexdigest(),
        }
    proto = d / "protocol.json"
    proto.write_text(json.dumps({"cases": packets, "status": "training_only"}))
    digest = ft.blind.digest(proto)
    ft.freeze(root, d, digest, 1)
    for k, v in questions.items():
        path = d / "prediction" / k
        path.mkdir(parents=True)
        (path / "inputs.json").write_text(v)
    first = ft.issue(root, d)
    assert first["statuses"] == {"a": {"new": "forecast"}, "b": {"new": "abstained"}}
    assert ft.run(root, d, digest, 2) == first
    (path / "inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="prediction inputs"):
        ft.issue(root, d)
