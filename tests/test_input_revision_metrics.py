"""Training-only endpoint contrast, auxiliary dependence and domain safeguards."""

import json
from copy import deepcopy

import pytest

from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.input_revision_metrics import measure


def _example():
    contract = {"targets": ["y"], "target_domains": {"y": "positive"}}
    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["f", "v"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": "a*f+g*(v-21)"},
            "parameters": {"a": 0.5, "g": 0.0},
            "initializers": {},
        },
        "evidence": {"offsets": {"y": "base"}},
        "revision": {"driver": "v", "target": "y", "baseline": 21, "free": ["g"]},
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3],
            "inputs": {"v": [21, 21 + 2 * i, 21, 21]},
            "auxiliaries": {"f": [0, 2 * i, 0, 0], "base": [6] * 4},
            "covariates": {},
            "targets": {"y": [7, 7 + 2.5 * i, 7 + 5 * i, 7 + 5 * i]},
        }
        for i in range(2)
    ]
    request = {"driver": "v", "target": "y", "pairs": schedule_pairs(rows, "v")}
    return contract, spec, {"a": 0.5, "g": 2.0}, rows, request


def test_contrast_conditional_effect_and_frozen_parent():
    args = _example()
    original = deepcopy(args)
    report = measure(*args, reference_params={"a": 0.5})
    assert args == original
    json.dumps(report, allow_nan=False)
    assert report["nmse"] == pytest.approx(0, abs=1e-12)
    assert report["event_targets"]["train_1"]["y"] == pytest.approx(0, abs=1e-12)
    assert report["adequate"] and report["effective"] and report["resolved"]
    assert not report["reasons"] and not report["conditional_reasons"]
    assert report["minima"] == {"y": 7, "y-base": 1}
    reference = report["reference"]
    assert reference["max_departure_sd"] == 0
    assert not reference["event_regressions"] and reference["improved"]
    assert not reference["parent_adequate"]
    (pair,) = report["pairs"]
    assert pair["adequate"] and pair["onset"] == 1 and pair["peak_time"] == 2
    assert pair["absolute_peaks"]["train_1"]["predicted_time"] == 2
    assert pair["absolute_peaks"]["train_0"]["observed_time"] == 0
    assert pair["observed"] == pair["predicted"] == 5
    assert pair["conditional"] == 4
    assert pair["series"]["conditional"] == [0, 2, 4, 4]


def test_perfect_comparison_can_mask_absent_driver():
    contract, spec, params, rows, request = _example()
    report = measure(contract, spec, params | {"a": 2.5, "g": 0}, rows, request, params)
    assert report["adequate"]
    assert not report["effective"] and not report["resolved"]
    assert report["reference"]["max_departure_sd"] > 0
    assert report["pairs"][0]["conditional"] == 0


def test_domain_failure_preserves_negative_minimum():
    contract, spec, params, rows, request = _example()
    report = measure(contract, spec, params | {"g": -2}, rows, request, params)
    assert report["minima"] == {"y": 4, "y-base": -2}
    assert "negative y contribution" in report["reasons"]
    assert report["reference"]["event_regressions"] == ["train_1"]
    assert not report["adequate"]


def test_bad_schedule_or_coefficient_identity():
    contract, spec, params, rows, request = _example()
    with pytest.raises(ValueError, match="matched fitting pairs"):
        measure(contract, spec, params, rows, request | {"pairs": []})
    with pytest.raises(ValueError, match="reference parameter"):
        measure(contract, spec, params, rows, request, {"g": 1})
    with pytest.raises(ValueError, match="revision parameters"):
        measure(contract, spec, {"g": 0}, rows, request)
    with pytest.raises(ValueError, match="differs"):
        measure(contract, spec, params, rows, request | {"target": "unknown"})
    rows[1]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="train trajectory"):
        measure(contract, spec, params, rows, request)
