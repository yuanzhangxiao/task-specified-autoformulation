"""Verify the multiplier sign for a rate-dependent active inequality."""

import numpy as np
import pytest

from scripts.audit_profile_gradient import active_duals


def test_envelope_recovers_profile_slope_when_constraint_moves():
    # min_x (x+r)^2 s.t. x >= 1-2r. Around r=0, optimum x=1-2r.
    a = h = np.array([[1.0]])
    b = np.array([0.0])
    rhs = x = np.array([1.0])
    active, dual, kkt = active_duals(a, b, h, rhs, x)
    assert active.tolist() == [0] and dual[0] == pytest.approx(2.0)
    assert kkt["stationarity"] == pytest.approx(0.0)
    assert 2.0 - dual[0] * 2.0 == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="Primal point"):
        active_duals(a, b, h, rhs, np.array([0.0]))
    with pytest.raises(ValueError, match="multipliers fail"):
        active_duals(a, b, h, rhs, np.array([2.0]))
