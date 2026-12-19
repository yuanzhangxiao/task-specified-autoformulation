"""The transfer check includes a missing equation and a parameter coupling."""

import numpy as np
import pytest

from scripts.cross_response import audit, controls, stress, structure


def test_cascade_integrates_linear_spline_not_euler():
    t = np.array([0.0, 0.02, 1.0, 3.1, 6.3, 12.0])
    rate = 2.0
    # For u=t, the downstream state is t - 2/r + (t+2/r) exp(-r t).
    truth = (
        t**2 / 2
        - 2 * t / rate
        + 3 / rate**2
        - (t / rate + 3 / rate**2) * np.exp(-rate * t)
    )
    assert stress.cascade(t, t, rate) == pytest.approx(truth, abs=1e-11)
    assert stress.cascade(t, 0 * t + 3, rate) == pytest.approx(3 * t)


@pytest.mark.parametrize("units", [False, True])
def test_shared_gain_cannot_be_changed_in_private_search(units):
    parent, rows, events = stress.fixture("tied", 0.0, units)
    pair = audit.finding(parent, rows)["primary"]
    assert structure.isolated(parent, rows, pair["target"]) == ["k"]
    assert pair["predicted"] == pytest.approx(-pair["observed"])
    # Only the deliberate coupling changes. On held schedules, both base
    # parents should have the same forecasts and the same four pair failures.
    assert controls.challenge(parent, events)["passed"] == 4
    assert {e["trajectory_id"] for e in rows}.isdisjoint(
        t["trajectory_id"] for t in events
    )
