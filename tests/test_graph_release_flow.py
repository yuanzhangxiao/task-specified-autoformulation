"""Automatic continuous recovery, protected stops and replay."""

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import flow
from tests.test_graph_release_construct import PROMPT
from tests.test_graph_release_flow_search import simulated


def test_continuous_feedback_recovers_and_freezes(tmp_path, monkeypatch):
    rows = simulated()
    prompt = PROMPT + " u must affect y. v must affect y."
    result = flow.fit(tmp_path, prompt, rows)
    assert result["route"] == "original"
    assert result["work"]["rollout_fits"] <= flow.POLICY["max_rollout_fits"]
    assert result["model"]["rule"] == "left"
    assert result["model"]["cost"] == 4
    assert flow.predict(result, [inputs(rows[0])])[0]["y"] == pytest.approx(
        rows[0]["targets"]["y"], abs=1.0e-5
    )
    with pytest.raises(ValueError, match="verified"):
        flow.predict(result | {"route": "abstain"}, [inputs(rows[0])])
    monkeypatch.setattr(flow, "_refine", lambda *x: pytest.fail("repeated work"))
    assert flow.fit(tmp_path, prompt, rows) == result
    with pytest.raises(ValueError, match="frozen"):
        flow.fit(tmp_path, prompt + " y must be positive.", rows)


def test_no_extra_model_search_on_a_contradiction(tmp_path):
    text = PROMPT + " u must affect y. u must not affect y."
    r = flow.fit(tmp_path, text, simulated())
    assert r["route"] == "abstain"
    assert r["work"]["rollout_fits"] == 0
