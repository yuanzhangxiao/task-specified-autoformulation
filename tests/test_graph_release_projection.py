"""Verify the conditional likelihood in independent contrast coordinates."""

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.graph_release.projection import Mixture, Projection, score, threshold


def test_pair_normalized_difference_cancels_offset_and_recovers_exact_power():
    b = np.array([[102.0, 96.0]])
    p = Projection.build(np.array([8, 8]))
    y = np.array([[-2.0, -4.0], [4.0, 7.0]])
    d = (y[:, 0] - y[:, 1]) / np.sqrt(2)
    a = (b[0, 0] - b[0, 1]) / np.sqrt(2)
    r = score(Mixture(b, np.zeros(1), np.ones(1)), p, y)
    np.testing.assert_allclose(r.conditioned, a * d - a**2 / 2)
    assert np.all(r.profile < r.conditioned)
    assert r.contrasts == 1


def test_density_matches_direct_conditional_mixture_for_unbalanced_groups():
    rng = np.random.default_rng(31)
    n = 11
    law = Mixture(
        rng.normal(size=(3, n)), np.log([0.7, 0.1, 0.2]), np.array([1.0, 1.5, 3.0])
    )
    g = np.array([0, 0, 1, 9, 8, 0, 0, 8, 9, 8, 1])
    p = Projection.build(g)
    x = rng.normal(size=(10, n))
    z = score(law, p, x)
    proj = np.linalg.qr((g[:, None] == np.unique(g)).astype(float), mode="complete")[0]
    k = len(np.unique(g))
    a = proj[:, :k]
    b = proj[:, k:]

    def ll(basis):
        residual = np.einsum("ijn,nm->ijm", x[:, None] - law.means, basis)
        return -0.5 * np.sum(residual**2, axis=-1) / law.sd**2 - basis.shape[
            1
        ] * np.log(law.sd)

    weights = ll(a) + law.log_weights
    expected = (
        logsumexp(weights + ll(b), axis=1)
        - logsumexp(weights, axis=1)
        + 0.5 * np.sum((x @ b) ** 2, axis=-1)
    )
    np.testing.assert_allclose(z.conditioned, expected, atol=1e-12)
    assert np.all(z.conditioned >= z.profile)
    np.testing.assert_allclose(
        score(law, Projection.build(np.arange(n)), x).conditioned, 0.0
    )


def test_malformed_laws_cannot_support_rejection():
    with pytest.raises(ValueError, match="scales"):
        Mixture(np.zeros((1, 2)), np.zeros(1), np.array([0.1]))
    with pytest.raises(ValueError):
        Projection.build(np.array([True]))
    with pytest.raises(ValueError):
        threshold(1.0)
    with pytest.raises(ValueError):
        score(
            Mixture(np.zeros((1, 3)), np.zeros(1), np.ones(1)),
            Projection.build(np.arange(2)),
            np.zeros(3),
        )
    with pytest.raises(ValueError):
        Mixture.bank({"members": {}}, {"y": 0.1})
