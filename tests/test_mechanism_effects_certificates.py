"""Compare higher-order certificates with independent analytic kernels."""

from fractions import Fraction as Q

import numpy as np

from scripts.mechanism_effects import certificates as c
from scripts.mechanism_effects.linear import analyze


def test_sign_change_inside_positive_tail_and_double_root():
    d = np.diag([-1, -2, -3]).tolist()
    for v, verdict in [
        # exp(-t) [(1 - 2 exp(-t))² + v]
        (Q(-1, 2), "changes"),
        (Q(0), "nonnegative"),
        (Q(1, 4), "nonnegative"),
    ]:
        result = analyze(d, [1, 1, 1], [1 + v, -4, 4])
        assert result["global"] == verdict
        assert result["proof"].endswith("interior_odd_root")
    assert analyze(d, [1, 1, 1], [-1, 1, 1])["global"] == "changes"


def test_taylor_jet_can_start_at_higher_order():
    for n in (3, 5, 7):
        d = np.diag([-3] * n) + np.diag([1] * (n - 1), k=-1)
        result = analyze(d.tolist(), [1] + [0] * (n - 1), [0] * (n - 1) + [-1])
        assert result["order"] == n - 1
        assert result["global"] == "nonpositive"
        assert result["proof"] == "convolution_of_positive_filters"


def test_bounded_oscillation_with_one_real_pole():
    for slow, weight, verdict in [
        (-2, 1, "changes"),
        (-1, 1, "nonnegative"),
        (-1, Q(1, 2), "changes"),
        (0, 2, "nonnegative"),
    ]:
        d = [[slow, 0, 0], [0, -1, -2], [0, 2, -1]]
        assert analyze(d, [1, 1, 0], [weight, 1, 0])["global"] == verdict


def test_discounted_moments_detect_opposite_integrals():
    zeros = tuple(map(Q, [0, 0, 1]))
    assert c._discounted(tuple(map(Q, [1, -2])), zeros)[0] == "changes"
    assert c._discounted(tuple(map(Q, [1, 2])), zeros) is None
    # exp(-t) (1 - 2t + 0.01 t^2) has negative integral.
    r = analyze([[-1, 0, 0], [1, -1, 0], [0, 1, -1]], [1, 0, 0], [1, -2, 0.02])
    assert r["proof"].startswith("negative_integral") and r["global"] == "changes"


def test_strict_routh_check():
    rng = np.random.default_rng(246)
    for n in range(1, 10):
        for _ in range(22):
            q = [*rng.integers(-5, 10, n).tolist(), 1]
            abscissa = np.roots(q[::-1]).real.max()
            if abs(abscissa) > 1e-7:
                assert c._hurwitz(list(map(Q, q))) == bool(abscissa < 0)
    assert not c._hurwitz(list(map(Q, [1, 0, 1])))
    assert not c._hurwitz(list(map(Q, [0, 1])))
