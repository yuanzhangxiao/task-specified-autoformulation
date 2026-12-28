"""Synthetic ties, small coordinate spreads, and equivalent schedule encodings."""

import json

import numpy as np
import pytest

from scripts.model_discovery import calibrate, channels, inputs
from tests.test_model_discovery_channels import additional
from tests.test_model_discovery_inputs import fresh


@pytest.mark.parametrize("origin", [False, True])
def test_predictive_tie_is_exposed_regardless_of_coordinate_names(origin):
    design = calibrate.Events.build([3] * 3, list("xyz"))
    y = np.tile(np.arange(3.0), 3)
    bad = y.copy()
    bad[6:] *= 3
    rows = [
        design.compare(y, dict(zip(("a", "b"), xy, strict=True)), origin=origin)
        for xy in [(y, bad), (bad, y)]
    ]
    assert rows[0]["nmse"] < 1e-28 and rows[1]["nmse"] > 3
    for row in rows:
        gap = row["sensitivity"]
        assert gap["groups_with_ties"] == 1
        assert gap["min_nmse"] < 1e-28
        assert gap["max_nmse"] == pytest.approx(10 / 3)
        assert gap["max_prediction_gap_sd"] > 4
        assert row["folds"][2]["tied"] == ["a", "b"]


def test_machine_range_and_signed_zero():
    a = channels.schedule_key({"time": [0.0, 1.0]})
    assert (
        a
        == channels.schedule_key({"time": [-0.0, 1]})
        == channels.schedule_key({"time": [0, 1]})
    )
    assert a != channels.schedule_key({"time": [0, 1 + 1e-12]})
    with pytest.raises(ValueError, match="Non-numeric"):
        channels.schedule_key({"time": [False, 1.0]})
    layout = calibrate.Events.build([4] * 3, list("abc"))
    x = np.tile(np.arange(4.0), 3)
    close = 1.0 + np.finfo(float).eps * x
    row = layout.compare(close, {"flat": close})
    assert row["near_constant_sensor"] and row["nmse"] == 0.0
    assert row["fixed"]["flat"]["all_events"]["nearly_constant"]
    for scale in (1.0e-180, 1.0e180):
        y = scale * x
        assert layout.variance(y) is None
        assert layout.compare(y, {"x": x})["nmse"] < 1e-25
        assert layout.compare(y, {"x": np.ones_like(x)})["nmse"] == pytest.approx(1.0)


def test_extra_channel_domain_is_checked(tmp_path):
    p, r, _ = fresh(tmp_path)
    t = inputs.load(p, r).data
    for d in ("nonnegative", "positive"):
        q, more = additional(
            p,
            r,
            changes=lambda task, law, rows, domain=d: task["channels"][-1].update(
                domain=domain
            ),
        )
        with pytest.raises(ValueError, match="domain"):
            channels.load(t, json.loads(r.read_text())["reading"], q, more)
