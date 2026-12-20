"""No implicit change to hypotheses, no withheld labels and no partial rosters."""

import json

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.automatic_graphs import pipeline, study
from tests.test_automatic_graphs_balance import data


def test_train_from_the_prompt_and_check_replay(tmp_path):
    text, rows = data()
    fit = pipeline.fit(tmp_path, text, rows[:-1])
    assert fit["status"] == "graph"
    assert fit == pipeline.fit(tmp_path, text, rows[:-1])
    assert fit["scientific_status"] == "unresolved"
    requests = {"last": inputs(rows[-1])}
    issued = pipeline.issue_all(fit, requests)
    curve = pipeline.predict(fit, list(requests.values()))[0]
    assert issued["selected"]["last"]["predicted"] == curve
    with pytest.raises(ValueError):
        pipeline.predict(fit, [rows[-1]])
    with pytest.raises(ValueError, match="Unverified"):
        pipeline.predict(fit | {"status": "tampered"}, list(requests.values()))
    with pytest.raises(ValueError):
        pipeline.fit(tmp_path, text + " More.", rows[:-1])


def test_whole_panel_refuses_unrelated_task_and_detects_mutation(tmp_path):
    src = tmp_path / "public"
    root = tmp_path / "panel"
    src.mkdir()
    text, rows = data()
    (src / "proposer_prompt.txt").write_text("Unknown scientific instructions.")
    (src / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    with pytest.raises(ValueError, match="separate"):
        study.run(src / "nested", [src], 1)
    result = study.run(root, [src], 1)
    assert study.verify(root, [src]) == result
    assert len(result["records"]) == 5
    for key, _, train, requests in study.jobs([src]):
        if not key.endswith("full"):
            assert set(requests).isdisjoint({r["trajectory_id"] for r in train})
        assert all("targets" not in e for e in requests.values())
    (src / "proposer_prompt.txt").write_text(text)
    with pytest.raises(ValueError):
        study.verify(root, [src])
