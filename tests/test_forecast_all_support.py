"""Issue a support warning using only the requested design and training designs."""

import pytest

from scripts.forecast_all import controls, support


@pytest.mark.parametrize("scale", [1.0, 0.1, 1000.0])
def test_broken_signal_relationship_survives_units(scale):
    train = [controls.design(a, a, scale) for a in (-1, 1)]
    check = support.monitor(train)
    assert support.changed(check, controls.design(0.25, 0.25, scale)) == {}
    event = controls.design(1, -1, scale)
    warning = support.changed(check, event)["inputs"]
    assert warning["names"] == ["u", "v"]
    assert warning["training_rank"] == 1 and warning["first_index"] == 1
    assert warning["maximum_distance"] == pytest.approx(0.5**0.5)
    with pytest.raises(ValueError, match="forbidden"):
        support.changed(check, dict(event, targets={"y": []}))
    with pytest.raises(ValueError, match="design"):
        support.monitor([event | {"targets": {}}])


def test_independent_variation_removes_warning():
    events = [controls.design(a, b) for a in (-1, 1) for b in (-1, 1)]
    assert support.monitor(events) == {}
