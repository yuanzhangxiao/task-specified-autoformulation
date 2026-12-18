"""Synthetic training-only checks for the one-input omission control."""

import json
import math
from fractions import Fraction

import numpy as np
import pytest

from scripts import omission_bound as audit


def _panel(*values):
    contract = {
        "initialization_mode": "shared_causal_initialization",
        "targets": ["y"],
        "external_inputs": ["u", "v"],
        "auxiliaries": ["a"],
        "fixed_covariates": ["c"],
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3],
            "targets": {"y": [0, x, 2 * x, 3 * x]},
            "inputs": {"u": [0, i, i, i], "v": [0] * 4},
            "auxiliaries": {"a": [1] * 4},
            "covariates": {"c": 1},
        }
        for i, x in enumerate(values)
    ]
    return contract, rows


def test_three_events_share_one_prediction_per_time():
    c, rows = _panel(1, 3, 7)
    result = audit.assess(c, rows, "u")
    # SSE of (1, 3, 7) about the common mean is 56/3, then 4x and 9x.
    sd = Fraction(result["scales"]["y"])
    exact = Fraction(56, 3) * 14 / (3 * 3 * sd**2)
    floor = result["training_nmse_lower_bound"]
    assert floor <= exact < math.nextafter(floor, math.inf)
    assert result["status"] == "complete" and result["mean_excluded"] is True
    assert result["witnesses"] == [
        {
            "target": "y",
            "events": ["train_0", "train_1", "train_2"],
            "time": 3,
            "observed": {"train_0": 3, "train_1": 9, "train_2": 21},
            "minimum_max_error": 9,
        }
    ]
    assert audit.assess(c, rows[::-1], "u") == result
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_later_divergence_preserves_earlier_groups_and_full_denominator():
    c, rows = _panel(1, 3, 7, 8)
    rows[2]["auxiliaries"]["a"][2] = math.nextafter(1, 2)
    rows[3]["time"][-1] = 4
    c["targets"].append("z")
    for r in rows:
        r["targets"]["z"] = [5] * 4
    report = audit.assess(c, rows, "u")
    # At knots 2 and 3 only (1, 3) stay together, even after a coincides again.
    var = np.var([r["targets"]["y"] for r in rows])
    y = (56 / 3 + 2 * (4 + 9)) / (3 * 4 * var)
    assert report["per_target"] == pytest.approx({"y": y, "z": 0})
    assert report["training_nmse_lower_bound"] == pytest.approx(y / 2)
    assert report["witnesses"] and report["mean_excluded"] is False


@pytest.mark.parametrize("change", ["target", "driver", "aux", "fixed", "time"])
def test_all_initial_readings_and_grids_must_agree(change):
    c, rows = _panel(1, 3)
    r = rows[1]
    if change == "target":
        r["targets"]["y"][0] = 1
    elif change == "driver":
        r["inputs"]["u"][0] = 1
    elif change == "aux":
        r["auxiliaries"]["a"][0] = math.nextafter(1, 2)
    elif change == "fixed":
        r["covariates"]["c"] = 2
    else:
        r["time"][-1] = 4
    result = audit.assess(c, rows, "u")
    assert result["training_nmse_lower_bound"] == 0 and not result["witnesses"]


def test_retained_input_and_identical_targets_give_no_conflict():
    c, rows = _panel(1, 3)
    assert audit.assess(c, rows, "v")["training_nmse_lower_bound"] == 0
    assert audit.assess(*_panel(1, 1), "u")["training_nmse_lower_bound"] == 0


def test_unshared_preparation_abstains():
    c, rows = _panel(1, 3)
    c["initialization_mode"] = "per_trajectory"
    result = audit.assess(c, rows, "u")
    assert result["status"] == "unsupported_preparation"
    assert result["training_nmse_lower_bound"] is None
    assert result["mean_excluded"] is False and not result["witnesses"]


@pytest.mark.parametrize("fault", ["split", "duplicate", "nan", "contract", "driver"])
def test_invalid_training_panels_fail_closed(fault):
    c, rows = _panel(1, 3)
    if fault == "split":
        rows[0]["trajectory_id"] = "val_0"
    elif fault == "duplicate":
        rows[0]["trajectory_id"] = "train_1"
    elif fault == "nan":
        rows[0]["inputs"]["u"][2] = math.nan
    elif fault == "contract":
        c["auxiliaries"] = []
    with pytest.raises(ValueError):
        audit.assess(c, rows, "a" if fault == "driver" else "u")
