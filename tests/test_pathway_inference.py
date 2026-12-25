"""Independent checks of the two projections and of shared-coefficient evidence."""

import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import chi2, multivariate_normal

from scripts.graph_release.bayes import Branch
from scripts.pathway_assessment.inference import compare, fixed_precision_power


def branch(name, mu, *xs):
    return Branch(
        name,
        frozenset(),
        np.array(mu),
        np.column_stack(xs) if xs else np.zeros((len(mu), 0)),
    )


def test_constant_means_and_nuisance_residual():
    first = branch("line", [1, 2, 3], [0, 5, 0])
    second = branch("fixed", [4, 2, 3])
    result = compare((first, second), [[2, 5, 6]], probabilities=[2, 3], alpha=0.025)
    assert (result.common_df, result.branch_df) == (1, (1, 2))
    assert result.common_p[0] == pytest.approx(chi2.sf(9, 1))
    assert result.branch_p[0] == pytest.approx([chi2.sf(1, 1), chi2.sf(13, 2)])
    assert not result.survives.any()
    assert result.aliases == ((0,), (1,))


def test_common_gaussian_integral_and_shared_coefficients():
    rng = np.random.default_rng(191)
    x = rng.normal(size=(2, 4))
    y = rng.normal(size=(13, 4))
    b = branch("coupled", [0.1] * 4, *x)
    both = (b, branch("null", [0] * 4))
    reference = np.column_stack(
        [
            multivariate_normal.logpdf(y, b.mu, np.eye(4) + x.T @ x),
            multivariate_normal.logpdf(y, np.zeros(4), np.eye(4)),
        ]
    )
    s = compare(both, y, probabilities=[1, 1], alpha=0.025)
    np.testing.assert_allclose(np.exp(s.log_mass), softmax(reference, axis=1))
    np.testing.assert_allclose(
        s.reweight([1, 3]), softmax(reference + np.log([1, 3]), axis=1)
    )
    with pytest.raises(ValueError, match="positive weight"):
        s.reweight([1, 0])


def test_degenerate_space_and_exact_aliases():
    a = branch("a", [0, 0])
    b = branch("b", [0, 0])
    same = compare((a, b), [[0, 0]], probabilities=[1, 9], alpha=0.04)
    assert same.branch_df == (0, 0) and same.common_df == 2
    np.testing.assert_allclose(np.exp(same.log_mass), [[0.1, 0.9]])
    assert same.survives.all() and same.aliases == ((0, 1),)
    c = branch("c", [0, 1e-15])
    different = compare((a, c), [[0, 0]], probabilities=[1, 9], alpha=0.04)
    assert different.aliases == ((0,), (1,))


def test_envelope_weakens_test_only():
    a = branch("free", [0] * 2, [1, 0])
    wide = Branch("wide", a.support, a.mu, a.loadings, np.array([[0], [1]]))
    s = compare((a, wide), [[0, 10]], probabilities=[1, 1], alpha=0.05)
    np.testing.assert_allclose(np.exp(s.log_mass), [[0.5, 0.5]])
    assert (s.common_df, s.branch_df) == (0, (1, 0))
    assert s.survives.tolist() == [[False, True]]


def test_calibration_and_power_independent_gaussian_draws():
    bank = (branch("null", [0, 0]), branch("alt", [0, 0], [1, 0]))
    y = np.random.default_rng(93).normal(size=(40_000, 2)) + np.array([2.75, 0])
    result = compare(bank, y, probabilities=[1, 1], alpha=0.025)
    for i, dist in enumerate([2.75, 0]):
        theoretical = fixed_precision_power(
            dist, common_df=1, branch_df=1 - i, alpha=0.025
        )
        assert (~result.survives[:, i]).mean() == pytest.approx(theoretical, abs=0.01)
    with pytest.raises(ValueError):
        fixed_precision_power(2, common_df=0, branch_df=0, alpha=0.025)


@pytest.mark.parametrize(
    ("p", "y", "alpha"),
    [
        ([1], [[1]], 0.05),
        ([1, 0], [[1]], 0.05),
        ([1, 1], [[1]], 0),
        ([1, 1], [1], 0.05),
        ([1, 1], [[np.nan]], 0.05),
    ],
)
def test_reject_invalid_inputs(p, y, alpha):
    bank = (branch("x", [0]), branch("y", [1]))
    with pytest.raises(ValueError):
        compare(bank, y, probabilities=p, alpha=alpha)
