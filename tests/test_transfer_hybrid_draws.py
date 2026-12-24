import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.transfer_hybrid import draws


def test_fresh_development_fixture_replays_and_keeps_arms_isolated():
    # Not the study seed.
    a, b = list(draws.synthetic(3)), list(draws.synthetic(3))
    assert len(a) == 48
    assert len({k.audit["group"] for k in a}) == 3
    for x, y in zip(a, b, strict=True):
        assert x.audit == y.audit
        np.testing.assert_equal(x.fitting.full.y, y.fitting.full.y)
        np.testing.assert_equal(x.outcome, y.outcome)
        assert x.fitting.split()[0].x.shape[0] == 9
        assert not hasattr(x.fitting, "audit")
        assert x.future.x.shape[0] in {12, 16}
        assert x.fitting.description == a[0].fitting.description
    assert not np.array_equal(next(draws.synthetic(410)).outcome, a[0].outcome)


@pytest.mark.parametrize("mode", range(4))
def test_independent_generator_flow(mode):
    x = np.ones((1, 9))
    k = 0.7

    def rate(_, s):
        a, b = s
        return k * np.array([b, 1 - a - 0.4 * b] if mode == 3 else [1 - a, a - b])

    a, b = solve_ivp(
        rate, [0, 8], [0, 0], rtol=1e-10, atol=1e-13, t_eval=np.arange(9)
    ).y
    np.testing.assert_allclose(
        draws._flow(x, k, mode)[0], (a, b, a - b, a)[mode], atol=1e-9
    )
