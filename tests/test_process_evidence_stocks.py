"""Integrated stock moments preserve starts and shared rate incidence."""

import numpy as np
import pytest

from scripts.feedback_paths.integrate import Field
from scripts.process_evidence.stocks import exposure, generate
from tests.test_process_evidence_coordinates import varying


def test_exposure_is_exact_on_held_intervals_with_resets():
    dt = np.array([1.0, 2.0, 3.0, 1.5])
    reset = np.array([True, False, True, False])
    level = np.array([1.0, 1.0, 1.0, 1.0])
    sink = 0.7 * np.ones(4)
    e = exposure(dt, reset, sink, 0.3, level)
    start = np.array([0.0, 1.0, 0.0, 3.0])
    np.testing.assert_allclose(e[:, 2], 0.7 * np.exp(-start) * (1.0 - np.exp(-dt)))
    np.testing.assert_allclose(e[:, 1], e[:, 0])
    np.testing.assert_allclose(e[:, 0] + e[:, 2], 0.7 * dt)
    assert not exposure(dt, reset, 0 * sink, 0, level).any()
    with pytest.raises(ValueError):
        exposure(dt, reset, -sink, 0, level)


def test_tied_stocks_from_positional_roles():
    b, _, data = varying()
    fits, tried = generate(b, data, "y1", ("u1",))
    assert tried > len(fits) > 1
    for err, m, p in fits:
        assert np.isfinite(err) and len(p) == Field.build(b, m).count
        assert set(m.flows[0].effects) == {"-y1", "-z1"}
        assert all(x >= 0 for x in p)
    assert generate(b, data, "y1", ("unseen",)) == ([], 0)
