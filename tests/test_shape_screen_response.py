"""A coarse pass can hide a loss of accuracy inside the old tolerance."""

import pytest

from scripts.shape_screen import response


def example(pred, rmse, *, adequate=True):
    item = {
        "driver": "a",
        "target": "b",
        "on": "c",
        "off": "d",
        "start": 4,
        "observed": 10.0,
        "peak_time": 9.0,
        "rms": 5.0,
        "predicted": pred,
        "rmse": rmse,
        "adequate": adequate,
        "mandatory": False,
        "informative": True,
    }
    return {"scope": "one", "pairs": [item]}


def test_worse_inside_tolerance_and_better_on_other_metric():
    before = [example(10.0, 1), example(10.01, 1)]
    after = [example(9.0, 0.2), example(9.1, 0.15)]
    c = response.compare(before, after)
    assert c["comparable"] == c["worse"] == c["better"] == 1
    row = c["pairs"][0]
    assert row["peak_error"] == "worse" and row["response_error"] == "better"
    assert row["still_adequate"]
    after[1]["pairs"][0]["peak_time"] = 10.0
    with pytest.raises(ValueError, match="Mismatched"):
        response.compare(before, after)


def test_unresolved_and_ineligible_pairs():
    assert response.direction([1.0, 1.01], [1.004, 1.006], 1.0) == "overlap"
    assert response.direction([1.0, 1.0], [1.0 + 1e-15] * 2, 1.0) == "overlap"
    before = [example(0, 3, adequate=False)] * 2
    assert not response.compare(before, [example(10.0, 0.0)] * 2)["comparable"]
    with pytest.raises(ValueError):
        response.direction([float("nan")] * 2, [1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        response.compare(before, before[:1])
