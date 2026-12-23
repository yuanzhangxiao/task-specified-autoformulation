"""The supplied signal and starts determine a reference, independent of predictions."""

from copy import deepcopy

import pytest

from scripts.official_test.responses import paired


def _event(name, u, y):
    return {
        "row": {
            "trajectory_id": name,
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "covariates": {},
            "targets": {"meter": y},
            "inputs": {
                "stimulus": [0.0, u, u, 0.0, 0.0],
                "drive": [0.0, 1.0, 0.0, 1.0, 0.0],
            },
            "auxiliaries": {"side": [0.0, u, 0.0, 0.0, 0.0]},
        },
        "model": "frozen",
        "fallback": False,
        "predicted": {"meter": [0.0, u, u, 1.0, 0.0]},
    }


def _pair(a, b):
    return paired(a, b, "stimulus", "meter", {"meter": 2.0}, ["meter"])


def test_separate_reference_and_changed_auxiliary():
    a = _event("fitted", 0, [0, 1, 2, 3, 1])
    b = _event("scored", 2, [0, 2, 4, 9, 2])
    mismatch = deepcopy(a)
    mismatch["row"]["inputs"]["drive"][3] = 5
    comparison = _pair([a, mismatch], [b])
    q = comparison["metric"]
    assert comparison["observed"] == [0, 1, 2, 6, 1]
    assert q["off"] == "fitted" and q["peak_time"] == 3
    assert q["error_at_peak"] == -6 and q["changed_auxiliaries"] == ["side"]
    assert q["rmse"] == pytest.approx((38 / 4) ** 0.5)
    assert not q["adequate"] and "mandatory" not in q


def test_refuse_missing_ambiguous_or_different_models():
    a = _event("fitted", 0, [0, 1, 2, 3, 1])
    b = _event("scored", 2, [0, 2, 4, 9, 2])
    with pytest.raises(ValueError, match="inactive"):
        _pair([a, a], [b])
    with pytest.raises(ValueError, match="active"):
        _pair([a], [b, b])
    with pytest.raises(ValueError, match="same fitted"):
        _pair([a], [b | {"model": "different"}])
    b["row"]["targets"]["meter"][0] = 9.0
    with pytest.raises(ValueError, match="inactive"):
        _pair([a], [b])
