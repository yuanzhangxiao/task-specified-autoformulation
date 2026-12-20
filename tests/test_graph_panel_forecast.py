"""Numerical alternatives cannot change the chosen model or alter its assessment."""

import json
from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_panel import build, forecast, freeze, panel
from scripts.graph_release import release
from tests.test_automatic_graphs_balance import data


def test_curve_is_causal_and_future_targets_refused(tmp_path):
    text, rows = data()
    root = tmp_path / "graph"
    base = build.train(root, text, rows[:-1])
    q = inputs(rows[-1])
    out = forecast.predict(root, [q])
    assert out["choice"] == base["artifact_sha256"]
    assert out["status_of_new_hypotheses"] == "unresolved"
    result = out["forecasts"][0]
    assert result["method"] == "balance"
    assert result["previous"] == "response_reference"
    assert result["comparison"]["disagreement"] > 0.0
    assert {"support_blend", "midpoint"} <= result["attempts"].keys()
    with pytest.raises(ValueError):
        forecast.predict(root, [rows[-1]])
    altered = deepcopy(q)
    altered["inputs"]["force"][-1] += 2.0
    other = forecast.predict(root, [altered])["forecasts"][0]
    for k in ("support_blend", "balance", "midpoint"):
        assert result["attempts"][k]["predicted"]["level"][:-1] == pytest.approx(
            other["attempts"][k]["predicted"]["level"][:-1], abs=1e-9
        )
    b = build.restore(root)
    b["decision"]["order"].reverse()
    with pytest.raises(ValueError, match="order"):
        forecast.one(b, q)


def test_incomplete_prediction_lock_and_changed_choice(tmp_path):
    _, rows = data()
    src = tmp_path / "inputs"
    root = tmp_path / "controls"
    out = tmp_path / "curves"
    src.mkdir()
    (src / "proposer_prompt.txt").write_text("Unrecognized task.")
    (src / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    assert release.packet(src)[1] == rows
    with pytest.raises(FileNotFoundError):
        freeze.run(root, [src], out, 1)
    a = panel.train(root, [src], workers=1)
    assert a == panel.verify(root, [src])
    b = freeze.run(root, [src], out, 1)
    assert b == freeze.verify(root, [src], out)
    first = next(out.rglob("curves.json"))
    text = first.read_text()
    first.write_text(text.replace("persistence", "wrong_source"))
    with pytest.raises(ValueError):
        freeze.verify(root, [src], out)
    first.write_text(text)
    d = next((root / src.name / "full").glob("decision.json"))
    d.write_text(d.read_text().replace("unresolved", "confirmed"))
    with pytest.raises(ValueError):
        freeze.verify(root, [src], out)
