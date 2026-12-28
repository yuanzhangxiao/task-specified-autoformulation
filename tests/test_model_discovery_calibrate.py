"""Check withholding at the group level, scale, polarity and insufficient evidence."""

import numpy as np
import pytest

from scripts.model_discovery import calibrate


def test_affine_stock_and_two_trajectories_sharing_design():
    layout = calibrate.Events.build([2, 3, 4, 3], ["same", "same", "another", "third"])
    x = np.linspace(-1.0, 1.0, 12)
    y = 4.0 - 2.0 * x
    signals = {"a": np.cos(x), "b": x}
    signed = layout.compare(y, signals)
    assert signed["nmse"] < 1e-28
    assert signed["selection_counts"] == {"b": 3}
    assert signed["fixed"]["b"]["all_events"]["gain"] == pytest.approx(-2.0)
    assert layout.compare(y, signals, origin=True)["nmse"] > 0.01
    z = y.copy()
    z[:5] += 1000.0
    changed = layout.compare(z, signals)
    a, b = [
        next(q for q in rec["folds"] if 0 in q["omitted"]) for rec in (signed, changed)
    ]
    assert a["omitted"] == [0, 1] and a == b
    assert changed["prediction"][:5] == signed["prediction"][:5]


def test_through_origin_boundary_and_unequal_event_sizes():
    layout = calibrate.Events.build([1, 9, 3], list("xyz"))
    x = np.arange(13, dtype=float)
    assert layout.compare(3 * x, {"z": x}, origin=True)["nmse"] < 1e-28
    a = layout.compare(-3 * x, {"z": x}, origin=True)
    assert a["fixed"]["z"]["all_events"]["status"] == "zero_boundary"
    constant = layout.compare(x, {"z": np.ones_like(x)})
    assert constant["fixed"]["z"]["all_events"]["status"] == "no_excitation"
    assert constant["prediction"][0] == pytest.approx((5 + 11) * 0.5)
    assert layout.compare(np.ones_like(x), {"z": x})["status"] == "constant_sensor"
    assert layout.compare(x, {})["status"] == "no_coordinate"
    assert (
        calibrate.Events.build([13], ["x"]).compare(x, {"z": x})["status"]
        == "no_independent_group"
    )
    with pytest.raises(ValueError):
        layout.compare(x, {"z": x[:-1]})
    with pytest.raises(ValueError):
        calibrate.Events.build([2, 3], ["x"])
