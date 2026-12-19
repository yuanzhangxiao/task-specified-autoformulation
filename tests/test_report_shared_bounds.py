"""Verify the distinction between computation and mechanism uncertainty."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_shared_bounds import STAGES, _claims, gains, read


def test_roster_prevents_reporting_a_partial_comparison(tmp_path):
    plan = sealed_write(
        tmp_path / "plan.json",
        {
            "training_only": True,
            "stages": list(STAGES),
            "settings": [[1, 0, "candidate"]],
        },
    )
    train = sealed_write(
        tmp_path / "fitting.json",
        {"plan": plan["artifact_sha256"], "loss": {"a": {"bounds": [0]}}},
    )
    sealed_write(
        tmp_path / "results.json",
        {
            "fitting": train["artifact_sha256"],
            "posterior": {"a": {"calls": [1], "scenarios": []}},
        },
    )
    with pytest.raises(ValueError, match="roster"):
        read(tmp_path)


def test_identical_predictions_and_different_labels_remain_visible():
    result = {"bound": 0.005, "largest_error": 0.00001, "p_full": [0.5, 0.5]}
    v = {
        "claims": [{"source": "f", "target": "", "kind": "input"}],
        "inputs": {"f": [2.0, 2.0]},
        "equal_forecasts": [{"slots": 2}],
        "common": {s: [0] for s in STAGES},
        "saved": dict.fromkeys(STAGES, 10),
        "scenarios": [dict.fromkeys(STAGES, result)],
    }
    row = _claims(v)[1]
    assert row == ["input f", "2 to 2", "0.500000", "0.500000", "2"]
    assert gains({"x": v})[0][1:3] == [1, 10]
