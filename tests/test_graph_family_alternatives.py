"""Test the second alternative against exhaustive constrained local optimization."""

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from scripts.graph_family import alternatives


@pytest.mark.parametrize("seed", range(7))
def test_exact_conditional_gain_interval(seed):
    rng = np.random.default_rng(seed)
    sizes = [4, 2, 1, 5, 6]
    event = np.repeat(range(len(sizes)), sizes)
    n, p, k = sum(sizes), 4, 12
    r, a, z = rng.normal(size=n), rng.normal(size=(n, p)), rng.normal(size=(n, k))
    a[:, 1] = a[:, 3] + 1e-12
    low = -rng.uniform(0.01, 1, p)
    low[0] = 0
    hi = rng.uniform(0.01, 1, p)
    keys = tuple(map(str, range(k)))
    result = alternatives.pair(r, a, z, low, hi, keys, sizes)
    first, challenge = map(int, result["chosen"])

    def solve(mask, ratio):
        previous = a[mask] * ratio
        bias = np.r_[-r[mask] * ratio, np.zeros(p + 1)]
        losses = []
        for x in z[mask].T:
            mat = np.vstack([np.c_[previous, x * ratio], 1e-3 * np.eye(p + 1)])
            fit = lsq_linear(
                mat,
                bias,
                bounds=(np.r_[low, -1], np.r_[hi, 1]),
                method="bvls",
                tol=1e-14,
            )
            losses.append(2 * fit.cost)
        return np.array(losses)

    assert first == np.argmin(solve(event >= 0, 1))
    deletions = np.array([solve(event != j, np.sqrt(5 / 4)) for j in range(5)])
    gains = np.maximum(deletions[:, first, None] - deletions, 0).mean(axis=0)
    for name, (lower, estimate, upper) in result["scores"].items():
        value = gains[int(name)]
        assert lower - 1e-9 <= value <= upper + 1e-9
        assert value == pytest.approx(estimate, abs=1e-9)
    assert max(gains) - gains[challenge] <= result["conditional_gap"] + 1e-9
    assert result["extra_solved"] <= 5 * k


def test_common_signal_challenges_high_amplitude_fit():
    args = (
        np.array([3.0, 2.0, 2.0]),
        np.zeros((3, 0)),
        np.array([[3.0, 1.6, 1.6], [3.0, 1.5, 1.5], [0.0, 2.0, 2.0]]).T,
        np.zeros(0),
        np.zeros(0),
        ("winner", "similar", "other"),
    )
    answer = alternatives.pair(*args, [1, 1, 1])
    assert answer["ordinary"] == ["winner", "similar"]
    assert answer["chosen"] == ["winner", "other"]
    assert answer["by_position"][0] > 0
    assert answer["extra_solved"] < answer["extra_screened"]
    assert alternatives.pair(*args, [3])["chosen"] == answer["ordinary"]
    for layout in ([], [1], [0, 3], [-2, 5], [1, 2.0]):
        with pytest.raises(ValueError):
            alternatives.pair(*args, layout)


def test_no_informative_direction_keeps_runner_up():
    result = alternatives.pair(
        np.zeros(8),
        np.ones((8, 1)),
        np.ones((8, 4)),
        np.zeros(1),
        np.ones(1),
        tuple("dcba"),
        [4, 4],
    )
    assert result["ordinary"] == result["chosen"] == ["a", "b"]
    assert result["conditional_gap"] == 0
