"""Exact Gaussian evidence and conservative enclosures for uncertain priors."""

import numpy as np
import pytest
from scipy.special import softmax

from scripts.ordered_assessment import bank, scale, simulate


def test_closed_form_matches_augmented_fit_at_any_strength():
    d = simulate.design("matched")
    rng = np.random.default_rng(420)
    y = rng.normal(size=(9, 256))
    fitted = scale.Robust.prepare(d)
    cfg = scale.settings()
    out = fitted.infer(y, cfg)
    low, high = out["lower"], out["upper"]
    assert np.all(high + 1e-13 >= low)
    assert np.max(out["numerical_gap"]) <= cfg["grid_tolerance_log"] / 2 + 1e-11
    terms = bank.equations(d, "broad")
    for strength in (0.1, 0.1713, 0.22, 0.95, 1.0):
        exact = []
        for i, x in enumerate(terms):
            a = x.copy()
            a[:, terms[0].shape[1] :] *= strength
            exact.append(bank.Linear.prepare(d, i, a).full(y))
        oracle = fitted.oracle(y, strength)
        assert oracle == pytest.approx(
            softmax(np.column_stack(exact), axis=1), abs=1e-12
        )
        masses = oracle @ scale.INSIDE.T
        assert np.all(low - 1e-12 <= masses) and np.all(high + 1e-12 >= masses)
        if strength == 1.0:
            assert oracle == pytest.approx(out["unit"])
    with pytest.raises(ValueError, match="Resolution"):
        fitted.infer(y, dict(cfg, max_intervals=1))


def test_interior_extrema_and_exact_subset_choice():
    m = scale.Spectrum(np.array([1.0]), np.eye(1))
    # The maximum is at s^2=0.519, strictly inside the interval.
    s = np.array([[1.519]])
    a, b, e, _ = m.range(s, -3, 0, 1e-4, 500)
    truth = m.evidence(s, np.log(0.519))[0, 0]
    assert b[0] <= truth <= b[0] + e[0] and a[0] < b[0]
    # N=1, C=2, H=4. At equal size use the larger mass.
    p = np.array(
        [[0.96, 0.02, 0.02], [0.02, 0.54, 0.44], [0.33, 0.34, 0.33], [0.45, 0.01, 0.54]]
    )
    assert list(scale.point_set(p, 0.95)) == [1, 6, 7, 5]
    with pytest.raises(ValueError):
        scale.lower_masses(np.ones((1, 3)), np.zeros((1, 3)))
