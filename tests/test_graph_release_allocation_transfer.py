"""Lock the matched allocation and the common prefix before forecast designs."""

import json
from hashlib import sha256

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import allocation_transfer as s
from tests.test_graph_release_flow_search import PROMPT, simulated


def test_lock_is_complete_before_any_forecast(tmp_path):
    out = tmp_path / "trial"
    out.mkdir()
    folder = tmp_path / "challenge"
    d = folder / "public" / "b"
    d.mkdir(parents=True)
    rows = simulated()
    (d / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    (d / "proposer_prompt.txt").write_text(
        PROMPT + " u must affect y. v must affect y."
    )
    events = json.dumps(
        {"name": "predict", "rows": [inputs(rows[0]) | {"trajectory_id": "novel"}]}
    )
    reg = {
        "prompt_sha256": s.blind.digest(d / "proposer_prompt.txt"),
        "train_sha256": s.blind.digest(d / "train.json"),
        "prediction_sha256": sha256(events.encode()).hexdigest(),
    }
    meta = folder / "protocol.json"
    meta.write_text(json.dumps({"cases": {"b": reg}, "status": "training_only"}))
    digest = s.blind.digest(meta)
    s.freeze(out, folder, digest)
    p = folder / "prediction" / "b"
    p.mkdir(parents=True)
    (p / "inputs.json").write_text(events)
    r = s.issue(out, folder)
    assert len(r["sha256"]) == 4
    assert all(stat["b"]["novel"] == "forecast" for stat in r["statuses"].values())
    assert s.run(out, folder, digest, workers=2) == r
    (out / "breadth.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed forecasts"):
        s.issue(out, folder)


def test_refuse_unequal_or_nonoverlapping_parent_fits():
    saved = {"initial_pool": 2, "residual_pool": 1}
    choices = {k: {"slots": ["a", "b"]} for k in s.allocation.ARMS}
    choices["prefix"] = {"slots": ["a"]}
    s._check(saved, choices)
    choices["transfer"] = {"slots": ["a"]}
    with pytest.raises(ValueError, match="Unequal"):
        s._check(saved, choices)
    choices["transfer"] = {"slots": ["b", "a"]}
    with pytest.raises(ValueError, match="matched"):
        s._check(saved, choices)
