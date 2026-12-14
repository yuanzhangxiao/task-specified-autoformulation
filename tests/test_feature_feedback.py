"""Training-only routing and shape screening for a localized peak."""

import json

import numpy as np
import pytest

from autoformalism.research.feature_feedback import _improves, feedback
from tests.test_recovery_peak_timing import _event, _score


def _case(existing=False):
    events = [
        _event(i, dose, error=-15 if i == 2 else 0)
        for i, dose in enumerate((20, 40, 70))
    ]
    rows = [r for r, _ in events]
    for row in rows:
        row["auxiliaries"]["signal"] = np.sqrt(row["targets"]["I"]).tolist()
    spec = {
        "graph": {
            "sources": {"I": ["signal"]},
            "variable_types": {"I": "differential"},
            "initializers": {"I": {"mode": "observed_initial", "channel": "I"}},
        },
        "formula": {
            "equations": {"I": "signal + signal**2" if existing else "signal"},
            "initializers": {},
            "parameters": {},
        },
        "evidence": {
            "screen_by_target": {
                "I": {"terms": ["signal", "signal^2"] if existing else ["signal"]}
            }
        },
    }
    inputs = ({"required_paths": []}, {"spec": spec, "target": "I"}, rows)
    prior = {
        "fit_ids": [r["trajectory_id"] for r in rows],
        "fit": {"rk4_substeps": 2, "scales": {"I": 1.0}, "parameters": {}},
        "feedback": {"stable": True},
        "branches": [{"timing": _score(*events)} for _ in range(2)],
    }
    evidence = {
        "status": "tradeoff",
        "trials": [
            {
                "source": "protected",
                "qualified": True,
                "settled": True,
                "within_budget": True,
                "regressions": [],
                "nmse": 0.01,
                "timing": {"train_0": 0, "train_1": 0, "train_2": -15},
            }
        ],
    }
    return inputs, prior, evidence


def test_catalog_selects_square_with_source_and_preserves_existing_square_baseline():
    result = feedback(*_case())
    json.dumps(result, allow_nan=False)
    assert result["action"] == "test_catalog_candidate"
    assert result["proposal"] == {
        "family": "quadratic",
        "source": "signal",
        "target": "I",
        "replace": None,
    }
    assert "70 g" in result["text"] and "signal" in result["text"]
    assert "Conditional" in result["screen_scope"]
    assert result["proxy"][1]["rmse"] < 1e-9
    current = feedback(*_case(existing=True))
    assert current["action"] == "request_hypothesis"
    assert current["proposal"] is None


def test_small_dose_or_small_margin_veto_and_required_path_preserved():
    baseline = {"rmse": 1, "by_dose_rmse": [1, 1, 1]}
    assert not _improves({"rmse": 0.8, "by_dose_rmse": [1.1, 0.5, 0.1]}, baseline)
    assert not _improves({"rmse": 0.99, "by_dose_rmse": [1, 1, 0.98]}, baseline)
    inputs, prior, evidence = _case()
    inputs[0]["required_paths"].append({"target": "I"})
    assert feedback(inputs, prior, evidence)["proposal"] is None


def test_correction_costs_are_replayed_from_the_same_trial():
    inputs, prior, evidence = _case()
    trial = evidence["trials"][0]
    trial["timing"]["train_2"] = 5
    assert feedback(inputs, prior, evidence)["action"] == "abstain"
    trial["timing"]["train_0"] = None
    trial.update(within_budget=False, regressions=["train_1"])
    result = feedback(inputs, prior, evidence)
    assert result["best_timing_trial"]["smaller_peaks_lost"] == ["train_0"]
    assert result["best_timing_trial"]["regressions"] == ["train_1"]
    assert "5 minutes" in result["text"]
    trial["timing"]["train_2"] = None
    assert feedback(inputs, prior, evidence)["action"] == "abstain"


def test_repair_or_incomplete_evidence_does_not_suggest_revision():
    inputs, prior, evidence = _case()
    for status, action in [("inconclusive", "abstain"), ("repaired", "retain")]:
        assert feedback(inputs, prior, {"status": status})["action"] == action
    for key in ("settled", "qualified"):
        evidence["trials"][0][key] = False
        assert feedback(inputs, prior, evidence)["action"] == "abstain"
        evidence["trials"][0][key] = True
    prior["branches"][0]["timing"]["events"]["train_1"]["error_minutes"] = -25
    assert feedback(inputs, prior, evidence)["action"] == "abstain"
    inputs[-1].append(_event(3)[0])
    with pytest.raises(ValueError, match="subset"):
        feedback(inputs, prior, evidence)
