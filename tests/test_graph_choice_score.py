"""Prevent silently dropping outcomes on a failed branch."""

import pytest

from scripts.graph_choice import score


def test_all_outputs_count_and_keep_missing_models_separate():
    y = [0.0, 2.0, 4.0, 2.0, 0.0, 1.0, 0.0, 0.0]
    row = {"time": list(range(len(y))), "targets": {"r": y}, "trajectory_id": "k"}
    success = {"status": "forecast", "predicted": row["targets"], "warnings": []}
    failure = {"status": "failed", "reason": "overflow"}
    starts = {
        "methods": dict.fromkeys(score.ARMS, "base"),
        "design": "request",
        "attempts": {"base": success},
        "failed": "compact",
        "parent_fallback": False,
        "unsupported_input_changes": ["w"],
    }
    options = {k: {"k": failure} for k in score.SMALL}
    record = score.event(row, starts, options, {"r": 1.0}, {"onset": 0})
    whole = score.event(row, starts, {}, {"r": 1.0}, {"onset": 0})
    out = score.summary([record, whole])
    assert out["n"] == out["fallback"] == out["unsupported"] == 2
    for k in score.ARMS:
        assert out["metrics"][k]["issued"] == 2
        assert out["metrics"][k]["mean"] == 0.0
    assert out["metrics"]["direct"]["issued"] == 1
    assert out["metrics"]["direct"]["own_fit_used"] == 0
    assert out["metrics"]["direct"]["failed"] == 1
    starts["attempts"]["base"] = failure
    with pytest.raises(ValueError):
        score.event(row, starts, options, {"r": 1.0}, None)
