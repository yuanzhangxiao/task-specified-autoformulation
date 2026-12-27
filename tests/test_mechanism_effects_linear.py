"""The transfer numerator can vanish even with active positive and negative paths."""

from fractions import Fraction as Q

import numpy as np
import pytest
from scipy.linalg import expm

from scripts.mechanism_effects import linear as lti


def test_cancellation_and_delayed_onset():
    k = lti.analyze([[-2, 0], [0, -2]], [1, 1], [1, -1])
    assert k["global"] == k["identity"] == "zero" and k["order"] is None
    assert k["polynomial"] == ["1"]
    k = lti.analyze([[-1, 0], [0, -2]], [1, 1], [1, -1])
    assert k["global"] == "nonnegative" and k["order"] == 1
    assert k["moments"] == ["0", "1", "-3", "7"]
    assert k["polynomial"] == ["2", "3", "1"]
    z = lti.analyze([[-2, 0], [1, -2]], [1, 0], [0, -4])
    assert z["global"] == "nonpositive" and z["order"] == 1


def test_sign_at_zero_does_not_decide_late_sign_and_scaling():
    k = lti.analyze([[-3, 0], [0, -1]], [1, 1], [-3, 1])
    assert k["initial"] == "negative" and k["global"] == "changes"
    assert lti.analyze([[-3, 0], [1, -3]], [1, 0], [1, -1])["global"] == "changes"
    assert lti.analyze([[-3, -2], [2, -3]], [1, 0], [0, 1])["global"] == "changes"
    k = lti.analyze([[-3, 0], [0, 333]], [1, 1], [1e-18, 0])
    assert k["global"] == "nonnegative" and len(k["polynomial"]) == 2
    assert lti.analyze([[2]], [-1], [1])["global"] == "nonpositive"


def test_exact_small_orders_and_invariance():
    rng = np.random.default_rng(162)
    t = np.array([[1, 3], [0, -1]])
    for _ in range(80):
        d = rng.integers(-3, 4, (2, 2))
        b, c = rng.integers(-3, 4, (2, 2))
        k = lti.analyze(d.tolist(), b.tolist(), c.tolist())
        moved = lti.analyze((t @ d @ t).tolist(), (t @ b).tolist(), (c @ t).tolist())
        assert moved == k
        assert k["global"] != "unresolved"
        samples = np.array([c @ expm(d * lag) @ b for lag in (0.01, 0.4, 1.2)])
        if k["global"] in {"zero", "nonpositive"}:
            assert max(samples) <= 1e-9
        if k["global"] in {"zero", "nonnegative"}:
            assert min(samples) >= -1e-9


def test_power_moments_long_chain_and_rank():
    d = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    k = lti.analyze(d, [1, 0, 0], [0, 0, Q(-1, 3)])
    assert k["order"] == 2 and k["initial"] == "negative"
    assert k["polynomial"] == ["0", "0", "0", "1"]
    q = lti.analyze(d, [0, 1, 0], [0, 0, 1])
    assert q["order"] == 1 and q["polynomial"] == ["0", "0", "1"]


@pytest.mark.parametrize("d", [[], [[1, 0]], [[None]], [["1"]], [[True]], [[np.inf]]])
def test_invalid_input(d):
    with pytest.raises(ValueError):
        lti.analyze(d, [1], [2])
