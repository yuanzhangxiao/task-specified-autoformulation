"""Separate level, timing and matched-response evidence on an irregular grid."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import coupled_metrics, paired_levels


def _example():
    """A rare excursion above a nonzero input baseline and two control events."""
    train, curves = [], []
    for i in range(3):
        if i == 1:
            time = [0, 1, 3, 6, 10]
            x, px = [10, 9, 5, 9, 10], [10, 5, 8, 9, 10]
            z, pz = [0] * 5, [0, 0, 0, 1, 0]
            d = [2] * 5
        else:
            on = int(i == 2)
            time = [0, 1, 2, 4, 8, 9, 10]
            delta = on * np.array([0, 0, 1, 6, 3, 0, 0])
            x = np.add(delta, [10, 11, 14, 13, 12, 11, 9]).tolist()
            px = np.add(delta, [10, 12, 12, 15, 11, 9, 8]).tolist()
            z, pz = (
                ([0, 0, 0, 1, 2, 0, 0], [0, 0, 0, 5, 2, 0, 0])
                if on
                else ([0] * 7, [0] * 7)
            )
            d = [2, 2, 2 + on, 2, 2, 2, 2]
        panel = {"trajectory_id": f"train_{i}", "time": time}
        train.append(
            panel
            | {
                "inputs": {"drive": d},
                "covariates": {},
                "auxiliaries": {},
                "targets": {"x": x, "z": z},
            }
        )
        curves.append(
            panel
            | {
                "observed": {"x": x.copy(), "z": z.copy()},
                "predicted": {"x": px, "z": pz},
            }
        )
    pair = {
        "driver": "drive",
        "on": "train_2",
        "off": "train_0",
        "start": 2,
        "target": "x",
        "peak_time": 4,
        "observed": 6,
    }
    return train, curves, {"x": 2.0, "z": 3.0}, pair


def test_equal_panel_weights_and_late_levels():
    train, curves, scales, pair = _example()
    before = deepcopy((train, curves, scales, pair))
    result = coupled_metrics.assess(train, curves, scales, pair)
    assert result == coupled_metrics.assess(train[::-1], curves[::-1], scales, pair)
    assert (train, curves, scales, pair) == before
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["training_only"] and result["unexposed_ids"] == ["train_0", "train_1"]
    x, z = (result["unexposed"][k] for k in ("x", "z"))
    assert x["nmse"] == pytest.approx(((15 / 6 + 25 / 4) / 2) / 4)
    assert z["nmse"] == pytest.approx((1 / 4) / 2 / 9)
    assert result["unexposed_nmse"] == pytest.approx((x["nmse"] + z["nmse"]) / 2)
    # The two late windows contain three readings and one reading respectively.
    assert x["late_rmse"] == pytest.approx(1)
    assert x["late_bias"] == pytest.approx(-2 / 3)
    assert x["final_rmse"] == pytest.approx(np.sqrt(0.5))
    assert x["final_bias"] == pytest.approx(-0.5)
    assert x["peak"]["late"] == 1 and x["peak"]["mae"] == 2
    assert x["dip"]["early"] == 1 and x["dip"]["mean_lag"] == -2
    assert z["peak"]["spurious"] == 1 and z["peak"]["mae"] is None


def test_paired_cancellation_and_off_peak_timing():
    train, curves, scales, pair = _example()
    r = coupled_metrics.assess(train, curves, scales, pair)
    assert r["paired"] == paired_levels.assess(curves, pair)
    assert r["paired"]["x"]["change_rmse"] == 0
    assert r["paired"]["x"]["common_share"] == pytest.approx(1)
    assert r["pair_levels"]["off"]["x"]["peak"]["lag"] == 2
    assert r["pair_levels"]["on"]["x"]["peak"]["lag"] == 0
    assert r["pair_levels"]["on"]["x"]["final_error"] == -1
    assert r["change"]["x"]["final_error"] == 0
    assert r["paired"]["z"]["observed_at_focal_peak"] == 1
    assert r["change"]["z"]["peak"]["observed"] == 2
    assert r["change"]["z"]["peak"]["predicted"] == 5
    assert r["change"]["z"]["peak"]["lag"] == -4
    curves[-1]["predicted"]["x"][4] += 7
    curves[0]["predicted"]["z"][0] += 10
    trial = coupled_metrics.assess(train, curves, scales, pair)
    assert trial["paired"]["x"]["change_rmse"] > 0
    assert trial["unexposed_nmse"] == r["unexposed_nmse"]


@pytest.mark.parametrize(
    ("values", "status"),
    [
        ([10, 10, 10, 10, 10, 10, 10.001], "weak"),
        ([10, 11, 13, 13, 11, 9, 9], "tied"),
        ([10, 11, 12, 13, 14, 15, 16], "boundary"),
    ],
)
def test_unresolved_prediction_not_scored_as_correct(values, status):
    args = _example()
    args[1][0]["predicted"]["x"] = values
    x = coupled_metrics.assess(*args)["unexposed"]["x"]
    assert x["peak"]["missing"] == 1 and x["peak"]["matched"] == 0
    assert x["peak"]["mae"] is None
    assert x["events"]["train_0"]["peak"]["predicted_status"] == status


@pytest.mark.parametrize(
    "fault",
    [
        "test_id",
        "missing",
        "observation",
        "forecast",
        "scale",
        "extra_exposure",
        "target",
    ],
)
def test_training_authentication(fault):
    train, curves, scales, pair = _example()
    if fault == "test_id":
        train[1]["trajectory_id"] = curves[1]["trajectory_id"] = "test_1"
    elif fault == "missing":
        curves.pop(1)
    elif fault == "observation":
        curves[1]["observed"]["x"][2] += 2
    elif fault == "forecast":
        curves[1]["predicted"]["x"][2] = np.inf
    elif fault == "scale":
        scales["x"] = 0
    elif fault == "extra_exposure":
        train[1]["inputs"]["drive"][2] = 3
    else:
        del scales["z"]
    with pytest.raises(ValueError):
        coupled_metrics.assess(train, curves, scales, pair)


@pytest.mark.parametrize(
    "patch",
    [
        {"driver": "unknown"},
        {"off": "train_1"},
        {"start": 1},
        {"on": "train_1"},
        {"peak_time": 8},
        {"observed": 1},
        {"changed_auxiliaries": ["extra"]},
    ],
)
def test_stale_pair(patch):
    train, curves, scales, pair = _example()
    with pytest.raises(ValueError):
        coupled_metrics.assess(train, curves, scales, pair | patch)
