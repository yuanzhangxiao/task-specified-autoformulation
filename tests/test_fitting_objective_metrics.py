"""Keep post-initial transfer errors and ordered insulin excursions distinct."""

import json
from copy import deepcopy

import pytest

from scripts.fitting_objective_metrics import aggregate, evaluate
from scripts.t2_meal_revision_fits import INFUSION, MEAL


def _example(name, y, p, targets=("T",)):
    row = {
        "trajectory_id": name,
        "time": list(range(len(y))),
        "targets": dict.fromkeys(targets, y),
        "inputs": {MEAL: [0, 1] + [0] * (len(y) - 2), INFUSION: [0] * len(y)},
    }
    return row, {
        "trajectory_id": name,
        "time": row["time"],
        "observed": deepcopy(row["targets"]),
        "predicted": dict.fromkeys(targets, p),
    }


def test_equal_events_with_fold_specific_scales_and_first_tied_extremum():
    a, pa = _example("train_000", [3, 1, 1, 3], [800, 4, 1, 1])
    b, pb = _example("train_001", [5, 4], [100, 5])
    first = evaluate([pa], [a], {"T": 2}, {})
    second = evaluate([pb], [b], {"T": 1}, {})
    summary = aggregate(first["events"] | second["events"])
    assert summary["nmse"] == pytest.approx((13 / 12 + 1) / 2)
    assert summary["rmse"]["T"] == pytest.approx(((13 / 3 + 1) / 2) ** 0.5)
    assert summary["observed_min_mae"]["T"] == 2
    assert summary["observed_max_mae"]["T"] == 1.5
    assert "captured" not in summary


def test_detecting_the_dip_does_not_credit_a_reversed_or_late_sequence():
    channels = ("I", "Gp", "U")
    a, pa = _example("train_000", [10, 15, 8, 7], [10, 7, 14, 10], channels)
    b, pb = _example("train_001", [10, 10, 10, 10], [10, 9, 8, 10], channels)
    c, pc = _example("train_002", [10, 12, 8, 10], [10, 9, 12, 8], channels)
    result = evaluate(
        [pa, pb, pc],
        [b, a, c],
        dict.fromkeys(channels, 1),
        {"calibration": {"resting_insulin": {"basal_level": 10}}},
    )
    json.dumps(result, allow_nan=False)
    assert result["observed_dips"] == result["captured"] == 2
    assert result["false_positives"] == 1
    assert result["observed_sequences"] == 2
    assert result["captured_sequences"] == 1
    assert result["sequences_by_observed_dip"] == 0
    assert result["captured_nadir_time_mae_min"] == 1.5
    assert result["peak_time_mae_min"] == pytest.approx(2 / 3)
    assert result["observed_nadir_mae"] == result["observed_min_mae"]["I"]


def test_mismatched_events_or_observations_cannot_be_silently_scored():
    row, curve = _example("train_000", [8, 9], [8, 10])
    with pytest.raises(ValueError, match="distinct"):
        evaluate([curve, curve], [row], {"T": 1}, {})
    for split in ("val_000", "test_000"):
        alt, forecast = _example(split, [8, 9], [8, 10])
        with pytest.raises(ValueError, match="training"):
            evaluate([forecast], [alt], {"T": 1}, {})
    with pytest.raises(ValueError, match="scales"):
        evaluate([curve], [row], {"T": 0}, {})
    with pytest.raises(ValueError, match="grid"):
        evaluate([curve | {"time": [0, 3]}], [row], {"T": 1}, {})
    curve["observed"]["T"][1] += 1
    with pytest.raises(ValueError, match="observations"):
        evaluate([curve], [row], {"T": 1}, {})
