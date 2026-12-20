"""The intervention study cannot pair predictions with an unrelated schedule."""

import pytest

from autoformalism.staged_topology import content_hash
from scripts.graph_family import exploration, supplement


def test_inputs_and_events_bound_to_fitted_interpretation(tmp_path, monkeypatch):
    model = {"a": 1}
    train = {"artifact_sha256": "a", "model": model}
    request = {"d": {"t": 0.5}}
    stamp = {"training": "a", "requests": content_hash(request), "external": True}
    monkeypatch.setattr(exploration, "identity", lambda: {"source": 1})
    pin = exploration.locks.pin(tmp_path, stamp, exploration.identity())
    monkeypatch.setattr(
        exploration.prefix,
        "calculate",
        lambda m, q: {"predicted": [0, q["t"]], "gap": 0, "review": False},
    )
    curves = exploration.prefix.batch(tmp_path / "events", pin, model, request)
    exploration.sealed_write(
        tmp_path / "issued.json", {"plan": pin, **stamp, "curves": curves}
    )
    same = supplement.confirm(tmp_path, train, request, True)
    assert same["curves"] == curves
    with pytest.raises(ValueError):
        supplement.confirm(tmp_path, train, {"d": {"t": 1.0}}, True)
    with pytest.raises(ValueError):
        supplement.confirm(tmp_path, {**train, "model": {"a": 2}}, request, True)
    with pytest.raises(ValueError):
        supplement.confirm(tmp_path, train, request, False)


def test_no_favorable_deletion_or_missing_outcome():
    curves = {
        "first": {"predicted": [1.0, 20.0], "gap": 0, "review": False},
        "second": {"failure": "invalid run"},
    }
    truth = {"first": [1.0, 16.0], "second": [0.0, 5.0]}
    score = supplement.losses(truth, curves, 2.0)
    assert score["first"]["nmse"] == 4.0
    assert score["second"]["failure"] == "invalid run"
    with pytest.raises(ValueError, match="Incomplete"):
        supplement.losses(truth, {"first": curves["first"]}, 2.0)
