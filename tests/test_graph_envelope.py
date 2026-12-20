"""Check interpolation bounds, exact matching and conflicting overlap."""

import numpy as np
import pytest

from scripts.graph_diagnosis import envelope


def test_seen_outside_both_ends_is_sharp_for_one_triple():
    t = np.array([0.0, 1.0, 2.0])
    u = np.array([t * i for i in (-1, 0, 1)])
    y = np.array([[0.0, 2.0, -1.0], [0.0, 5.0, -9.0], [0.0, 1.0, -3.0]])
    result = envelope.audit(t, u, [0] * 3, y)
    assert result["witness"]["indices"] == [0, 1, 2]
    assert result["witness"]["sample"] == 2
    assert result["minimum_max_abs"] == 3
    # Fit midpoint to the nearer endpoint and move both halfway.
    prediction = np.array([[0.0, 3.5, -1.0], [0.0, 3.5, -6.0], [0.0, 1.0, -6.0]])
    assert result["minimum_mse"] == pytest.approx(
        np.mean((prediction[:, 1:] - y[:, 1:]) ** 2)
    )
    assert result["minimum_nmse"] == pytest.approx(result["minimum_mse"] / np.var(y))
    assert not envelope.audit(t, u, [0] * 3, prediction)["observed_violation"]
    y[1, 0] = 1.0
    assert envelope.audit(t, u, [0] * 3, y)["triples"] == 0


def test_requires_every_driver_and_start_with_exact_midpoint():
    u = np.array(
        [[[2.0, 1.0], [1.0, 2.0]], [[2.0, 2.0], [1.0, 4.0]], [[2.0, 3.0], [1.0, 6.0]]]
    )
    starts = np.zeros((3, 2))
    assert envelope.midpoints(u, starts) == [(0, 1, 2)]
    starts[1, 1] = 1.0
    assert not envelope.midpoints(u, starts)
    starts.fill(0)
    u[1, 0, 1] = np.nextafter(2.0, 3.0)
    assert not envelope.midpoints(u, starts)
    assert not envelope.midpoints(u, u[:, :, 0])
    assert not envelope.midpoints(np.zeros_like(u), starts)
    with pytest.raises(ValueError):
        envelope.midpoints(u, np.zeros(4))
    with pytest.raises(ValueError):
        envelope.audit([1.0, 0.0], u, starts, np.ones((3, 2)))


def test_never_count_shared_evidence_twice():
    u = np.array([[0.0, a] for a in [-2, -1, 0, 1, 2]])
    y = np.zeros_like(u)
    y[2, 1] = 10
    result = envelope.audit([0, 1], u, np.zeros(5), y)
    assert result["violating_triples"] == 2
    assert result["minimum_mse"] == 10
    flat = envelope.audit([0, 1], u, np.zeros(5), np.zeros_like(u))
    assert flat["minimum_nmse"] is None
    assert flat["witness"] is None
    assert envelope.audit([0, 1], u, np.arange(5), y)["triples"] == 0
