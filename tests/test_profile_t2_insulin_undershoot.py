"""Verify the cause-specific training profile keeps the model and cohort fixed."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import profile_t2_insulin_undershoot as diagnostic


def test_shared_gain_replay_scores_every_event_without_exposing_targets(monkeypatch):
    endpoint = {
        "family": "glucose_suppression",
        "qualified": True,
        "fit_ids": ["train_000", "train_001"],
        "fasting_glucose": 150,
        "parameters": {"suppression_gain": 0.01, "other": 17},
        "scales": {"I": 1, "Gp": 1, "U": 1},
    }
    rows = {
        k: {
            "trajectory_id": k,
            "time": [0.0, 1.0, 2.0],
            "targets": {
                "I": [10, 9 if i == 0 else 10, 10],
                "Gp": [150, 145, 150],
                "U": [2, 2, 2],
            },
            "inputs": {diagnostic.engine.MEAL: [0, 0, 0]},
        }
        for i, k in enumerate(endpoint["fit_ids"])
    }
    before = deepcopy(endpoint)

    def simulate(candidate, row):
        assert row["targets"] == {"Gp": [150], "I": [10]}
        assert candidate["parameters"]["other"] == 17
        gain = candidate["parameters"]["suppression_gain"]
        return {
            "I": np.array([10, 10 - gain, 10]),
            "Gp": [150, 145, 150],
            "U": [2, 2, 2],
        }

    monkeypatch.setattr(diagnostic.engine, "predict", simulate)
    out = diagnostic.profile(endpoint, rows)
    assert endpoint == before
    assert out["profile"]["0"]["events"]["train_001"]["time_at_observed_nadir"] == 1
    assert out["profile"]["0"]["mean_nmse"] == pytest.approx(1 / 12)
    assert out["profile"]["0.5"]["mean_nmse"] == pytest.approx(1 / 24)
    ranked = out["zero_to_one_descending_nmse_change"]
    assert ranked[0]["event"] == "train_001" and ranked[0]["change"] > 0
    assert ranked[1]["event"] == "train_000" and ranked[1]["change"] < 0
    entry = out["profile"]["1"]["events"]["train_000"]
    assert entry["time_at_observed_nadir"] == 1 and entry["signed_error_at_nadir"] == 0


def test_profile_rejects_foreign_events_before_forecasting():
    endpoint = {
        "family": "glucose_suppression",
        "qualified": True,
        "fit_ids": ["val_000"],
    }
    with pytest.raises(ValueError, match="training cohort"):
        diagnostic.profile(endpoint, {"val_000": {"trajectory_id": "val_000"}})
