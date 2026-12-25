"""A training audit must not give the selected model its future targets."""

import pytest

from autoformalism.research.formal_task import Task
from scripts.pathway_assessment import replay
from scripts.pathway_assessment.public import PublicCase
from tests.test_formal_task import case
from tests.test_pathway_crossing import pair


def test_replay_uses_declared_starts_and_drivers(monkeypatch):
    task = Task.model_validate(case("delayed_path"))
    data = PublicCase(
        task,
        pair(),
        {"model": "pin", "possible": [["x", "z", "path"]]},
        {"x": "u", "z": "y"},
    )
    items = replay.bounded(data.rows, {"y": 0})
    monkeypatch.setattr(replay.realize, "graph", lambda _: None)

    def issue(_model, requests):
        assert len(requests) == 2
        assert requests[0]["initial"] == {"z": 0}
        assert requests[1]["inputs"]["x"] == [0, 2, 0, 0, 0, 0]
        assert "targets" not in requests[0]
        return [{"z": [0] * 6}, {"z": [0, 1, 2, 1, 0.5, 0]}]

    monkeypatch.setattr(replay.realize, "predict", issue)
    out = replay.score(data, {}, items, alpha=0.025)
    (c,) = out["comparisons"]
    assert not c["predicted_strict_reversal"] and not c["path_in_graph"]
    assert 0 < c["sigma_below_for_simultaneous_band"] < c["minimum_worst_error"]
    assert c["predicted_at_observed_extrema"] == [-2.0, -0.5]
    with pytest.raises(ValueError):
        replay.score(data, {}, items, alpha=1)
