"""Verify the adaptive calculation on a pulse with a closed form."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.flow_verifier import adaptive, observation
from tests.test_flow_verifier_clamp import panel, system
from tests.test_flow_verifier_observation import declared, level


def test_adaptive_response_matches_analytic_intervention():
    t = panel()
    _, s = system(t)
    f = observation.Field.bind(declared(t, 1), t.data.mesh, level(t))
    ref = adaptive.simulate(f, s, "z1", "y1", 8)[0]
    k = np.arange(1, 61)
    assert ref.issues == ("", "", "")
    assert ref.values[0].tolist() == [0.0] * 61
    assert ref.values[1, 1:] == pytest.approx(np.exp(1 - k) - np.exp(-k), abs=1e-9)
    assert ref.values[2, 1:] == pytest.approx(np.ones(60))
    invalid = replace(f, system=replace(f.system, start=np.array([[0.0, 1.0]])))
    with pytest.raises(ValueError, match="Mismatched"):
        adaptive.simulate(invalid, s, "z1", "y1", 8)
    with pytest.raises(ValueError):
        adaptive.simulate(f, s, "y1", "y1", 8)


def test_irregular_clock_retains_all_changes_in_slope():
    clock = np.array([0.0, 0.3, 1.0, 1.5, 3.0, 6.0])
    drive = np.array([0.0, 0.3, 1.0, 0.5, -1.0, -1.0])
    u = np.vstack((drive, 2 * drive))
    assert adaptive.knots(clock, u).tolist() == [0, 2, 4, 5]
    assert adaptive.interpolate(clock, u, 1.75).tolist() == [0.25, 0.5]
    with pytest.raises(ValueError):
        adaptive.knots(clock[::-1], u)
