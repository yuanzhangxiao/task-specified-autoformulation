"""The fast design matrix and independent rollout solve the same equations."""

import numpy as np
import pytest

from scripts.shape_response import transfer


def test_coupled_cycle_convolution_agrees_with_irregular_recurrence():
    rng = np.random.default_rng(7)
    m = {
        "states": ["x", "z", "y"],
        "targets": ["x", "y"],
        "A": [[-2.0, 0.0, 0.2], [0.3, -1.0, 0.2], [0.0, 1.0, -2.0]],
    }
    sd = {"x": 10.0, "y": 0.3}
    t = np.linspace(0.0, 1.0, 35)
    shapes = rng.normal(size=(3, len(t), 5))
    shapes[:, 0] = 0.0
    fast = transfer.Effect(m, t[1], len(t), sd)
    w = rng.normal(size=(2, 5))
    pred = fast.design(shapes) @ w.ravel()
    scale = np.array(list(sd.values()))
    for j, seq in enumerate(shapes):
        expected = transfer.propagate(m, t, (seq @ w.T) * scale)
        np.testing.assert_allclose(pred[j] * scale, expected, rtol=1e-12, atol=1e-12)
        assert np.array_equal(
            expected[:22], transfer.propagate(m, t[:22], (seq[:22] @ w.T) * scale)
        )
    with pytest.raises(ValueError):
        fast.design(shapes + 1.0)
