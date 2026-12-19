"""Checks for matched single-input changes under exact observations."""

import json

import numpy as np
import pytest

from scripts.isolated_response import audit


def _row(i):
    return {
        "trajectory_id": f"train_{i}",
        "time": [3.0, 3.5, 4.0, 5.0],
        "inputs": {"driver": [0.0, 0.0, i, i], "other": [2.0] * 4},
        "auxiliaries": {"a": [3.0] * 4},
        "covariates": {"level": 3.0},
        "targets": {
            "height": [1.0, 1.0, 1.0 - 4 * i, 1.0 - i],
            "volume": [2.0, 2.0, 2.0, 2.0 + i],
        },
    }


def _pred(*ids):
    return {
        "claims": [
            {"kind": "path", "source": "driver", "target": "height"},
            {"kind": "input", "source": "driver", "target": ""},
        ],
        "targets": ["volume", "height"],
        "rows": [{"truth": [True, x]} for x in (False, True, True)],
        "predictions": [
            [
                [[2.0, 1.0], [2.0, 1.0], [2.0, 1.0 - i * k], [2.0 + i * k, 1.0]]
                for i in ids
            ]
            for k in (0.0, 3.0, 5.0)
        ],
    }


def test_signed_witness_strongest_pair_elapsed_time_and_counts():
    rows = [_row(i) for i in (2, 0, 1)]
    result = audit(rows, _pred(2, 0, 1))
    json.dumps(result, allow_nan=False)
    assert result == audit(list(reversed(rows)), _pred(1, 0, 2))
    volume, height = result
    assert height["claim_index"] == 1
    assert height["pair"] == ["train_0", "train_2"]
    assert height["count"] == 3
    assert height["source"] == "driver"
    assert height["target"] == "height"
    assert height["time"] == [0.0, 0.5, 1.0, 2.0]
    assert height["elapsed"] == height["onset"] == 1.0
    assert height["difference"] == [0.0, 0.0, -8.0, -2.0]
    assert height["observed"] == -8.0
    assert height["bound"] == 4.0
    assert height["with"]["count"] == 2
    assert height["with"]["min"] == -10.0
    assert height["with"]["max"] == -6.0
    assert height["without_identical"]
    assert height["without"]["high"] == height["without"]["low"] == [0.0] * 4
    assert volume["elapsed"] == 2.0
    assert volume["observed"] == 2.0


def test_chronology_is_exact_and_separate_from_design_isolation():
    rows = [_row(0), _row(1)]
    rows[1]["targets"]["volume"][1] = np.nextafter(2.0, 3.0)
    for r in audit(rows, _pred(0, 1)):
        assert r["isolated"] is True
        assert r["preceding_targets"] == ["volume"]
        assert r["preceding_max"] == {"volume": np.spacing(2.0), "height": 0.0}
    rows[1]["inputs"]["driver"][0] = 0.25
    for r in audit(rows, _pred(0, 1)):
        assert r["onset"] == 0.0
        assert r["preceding_targets"] == []
        assert r["preceding_max"] == {"volume": 0.0, "height": 0.0}


def test_auxiliary_change_and_absent_slot_difference_are_observed():
    rows = [_row(0), _row(1), _row(2)]
    rows[2]["auxiliaries"]["a"][-1] = 1.0
    p = _pred(0, 1, 2)
    # A no-use label alone does not guarantee identical forecasts.
    p["predictions"][0][2][-1][1] += 1
    h = [r for r in audit(rows, p) if r["target"] == "height"]
    assert len(h) == 2
    changed, matched = h
    assert not changed["isolated"] and changed["differing_auxiliaries"] == ["a"]
    assert changed["count"] == 2
    assert changed["without"]["min"] == changed["without"]["max"] == 0.0
    assert not changed["without_identical"]
    assert matched["isolated"] and matched["without_identical"]
    assert matched["count"] == 1
    assert matched["bound"] == 2.0


@pytest.mark.parametrize(
    "field,key",
    [
        ("targets", "height"),
        ("covariates", "level"),
        ("inputs", "other"),
        ("time", None),
    ],
)
def test_unequal_start_or_design_skips_pair(field, key):
    rows = [_row(0), _row(1)]
    if key is None:
        rows[1][field][-1] += 1
    elif field == "covariates":
        rows[1][field][key] += 1
    else:
        rows[1][field][key][0] += 1
    assert audit(rows, _pred(0, 1)) == []


def test_missing_rival_does_not_certify_equal_responses():
    p = _pred(0, 1)
    p["rows"][0]["truth"][1] = True
    for r in audit([_row(0), _row(1)], p):
        assert r["without"] is r["without_identical"] is None
    assert audit([_row(1)], _pred(1)) == []


def test_reject_misalignment_nontraining_or_nonfinite():
    rows = [_row(0), _row(1)]
    with pytest.raises(ValueError):
        audit(rows, _pred(0))
    p = _pred(0, 1)
    p["predictions"][0][0][0][0] = float("nan")
    with pytest.raises(ValueError):
        audit(rows, p)
    rows[1]["trajectory_id"] = "val_1"
    with pytest.raises(ValueError):
        audit(rows, _pred(0, 1))
