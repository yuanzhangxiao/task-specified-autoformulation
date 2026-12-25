"""A matched schedule on an upstream command is not a mediator intervention."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import chi2

from scripts.pathway_assessment.witness import Pair, p_values

PAIR = Pair("X", "Y", (0, 1), (0, 1), True, True, ("B",), True, True)


def test_difference_uses_both_variances_and_declared_subset():
    y = np.array([[[5, 1, 200], [0, 6, 0]]])
    sd = np.array([[3, 3, 1], [4, 4, 1]])
    assert p_values(y, sd, PAIR, delayed=True) == pytest.approx([chi2.sf(2, 2)])
    dynamic = replace(PAIR, algebraic_endpoint=False)
    assert p_values(y, sd, dynamic, delayed=False) == pytest.approx([chi2.sf(2, 2)])


@pytest.mark.parametrize(
    "fields",
    [
        {"common_preparation": False},
        {"isolated_change": False},
        {"equal_present": False},
        {"algebraic_endpoint": False},
        {"times": (1, 1)},
        {"events": (0, 0)},
        {"blocked": ("X",)},
        {"times": (0, 3)},
    ],
)
def test_no_unsupported_delay_claim(fields):
    with pytest.raises(ValueError):
        p_values(
            np.ones((1, 2, 2)), np.ones((2, 2)), replace(PAIR, **fields), delayed=True
        )


def test_no_undeclared_noise_or_implicit_covariance():
    with pytest.raises(ValueError, match="noise"):
        p_values(np.ones((1, 2, 2)), np.zeros((2, 2)), PAIR, delayed=True)
