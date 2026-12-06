"""Verify paired-loss accounting and support on piecewise-linear input intervals."""

import pytest

from scripts.report_scalar_intervention_correction import active_events, fitting_changes


def test_one_event_can_determine_the_direction_of_the_mean_change():
    old = {"train_a": {"nmse": 0.8}, "train_b": {"nmse": 0.05}}
    new = {"train_a": {"nmse": 0.2}, "train_b": {"nmse": 0.1}}
    rows = fitting_changes(old, new)
    assert rows["train_a"]["contribution"] == pytest.approx(0.3)
    assert rows["train_b"]["contribution"] == pytest.approx(-0.025)
    with pytest.raises(ValueError, match="paired"):
        fitting_changes(old, {})


def test_product_can_be_active_between_two_zero_product_knots():
    def data(x, y):
        return {"supplied": {"x": x, "y": y}}

    events = {"train_a": data([0, 1], [1, 0]), "train_b": data([1, 2], [0, 0])}
    assert active_events(events, {"inputs": ["x", "y"], "centers": [0, 0]}) == [
        "train_a"
    ]
