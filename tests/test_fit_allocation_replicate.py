"""A second implementation of the continuous response checks all supported modes."""

import numpy as np
import pytest

from scripts.fit_allocation import replicate
from scripts.transfer_hybrid import modes


@pytest.mark.parametrize("mode", ["direct", *modes.MODES])
def test_reconstruct_dynamics(mode):
    x = np.random.default_rng(4145).normal(size=(3, 55, 2))
    terms = [
        modes.Term(
            driver=d,
            mode=mode,
            op="tanh(A*X)",
            after=i == 1 and mode != "direct",
            rate=0.23,
            zeta=0.35,
            scale=1.3,
        )
        for i, d in enumerate(["x1+x2", "x1-x2", "x1*x2", "x2"])
    ]
    slopes = [0.75, -0.13, 1.70, 0.81, -0.03]
    y = (modes.matrix(modes.controls(x, [1.0, 1.0]), tuple(terms)) @ slopes).reshape(
        3, 55
    )
    proposed = {"refit": slopes, "pick": {"terms": [t.record() for t in terms]}}
    z = replicate.replay(proposed, x, {})
    np.testing.assert_allclose(z, y, atol=2e-12)
    assert replicate.check(z, y, np.std(y)) < 1e-12


def test_unknown_and_incorrect():
    with pytest.raises(ValueError, match="driver"):
        replicate.channel("x3+unknown", np.ones((1, 33, 2)))
    with pytest.raises(ValueError, match="state dynamics"):
        replicate.response("unknown", np.ones((1, 33)), 1.0, 0.1)
    with pytest.raises(ValueError, match="reconstruction differs"):
        replicate.check(np.array([1e-7]), np.array([2e-7]), 1e-9)
