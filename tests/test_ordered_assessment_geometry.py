"""Check orthogonality, saturation and unchanged-prefix assumptions."""

import numpy as np
import pytest
from scipy.linalg import toeplitz

from scripts.ordered_assessment import geometry as g


def _example():
    return np.array(
        [
            [[0, 0, 0, 0], [1, 1, 1, 1]],
            [[0, 1, 0, 0], [1, 1, 1, 1]],
            [[0, 1, 0, 0], [1, 1, 1, 1]],
            [[0, 3, 0, 1], [1, 1, 1, 1]],
        ],
        float,
    )


@pytest.mark.parametrize("rho", [0.0, -0.3, 0.8])
def test_replicates_are_not_additional_mechanism_directions(rho):
    x = _example()
    raw = g.build(x, 0)
    # Between three current values at the first sample, two at the last.
    # After return, three distinct pasts at sample two and two in the last zero.
    assert raw.dimensions == (3, 3)
    a, b = raw.basis(rho)
    a, b = (v if rho else v.toarray() for v in (a, b))
    d = np.vstack([a, b])
    cov = np.kron(np.eye(4), toeplitz(rho ** np.arange(3)))
    assert d @ cov @ d.T == pytest.approx(np.eye(6), abs=1e-12)
    w = g.whiten(np.eye(12), 3, rho)
    assert w @ cov @ w.T == pytest.approx(np.eye(12), abs=1e-12)
    np.testing.assert_allclose(d @ np.tile([2, 3, -4], 4), 0, atol=1e-12)
    np.testing.assert_allclose(b @ x[:, 0, 1:].ravel() ** 2, 0, atol=1e-12)
    assert np.linalg.norm(b @ x[:, 0, :-1].ravel()) > 0
    with pytest.raises(ValueError):
        g.whiten(np.zeros(4), 3, rho)


def test_current_change_and_equal_past_are_different_information():
    x = _example()[:2]
    assert g.build(x, 0).dimensions == (1, 2)
    assert g.build(x, 1).dimensions == (0, 0)
    assert g.build(x, 0, [0, 1]).dimensions == (0, 0)
    x[1, 1, 2] += 1e-12
    assert g.build(x, 0).dimensions == (1, 0)
    x[1, 0, 0] = 1
    b = g.build(x, 0)
    assert b.dimensions == (0, 0)
    assert b.basis(0.1)[0].shape == (0, 6)
    with pytest.raises(ValueError):
        b.basis(1)


def test_permutation_and_input_validation():
    x = _example()
    assert g.build(x[::-1, ::-1], 1).dimensions == g.build(x, 0).dimensions
    for q in (2, True, -1):
        with pytest.raises(ValueError):
            g.build(x, q)
    with pytest.raises(ValueError):
        g.build(x, 0, [1])
    with pytest.raises(ValueError):
        g.build(x * np.nan, 0)
