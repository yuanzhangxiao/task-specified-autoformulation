"""Check evaluator identities against the public contrasts and independent flow."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.ordered_assessment import geometry
from scripts.probability_challenge import systems as s


def test_observable_contrasts_vs_independent_reference():
    rng = np.random.default_rng(30)
    for regime in s.REGIMES:
        x = s.schedules(rng, regime, False, 23, 8, [2, 1, 0])
        y = rng.normal(size=x[:, 2].shape)
        sizes = s.known_sizes(x, y, 2)
        order = rng.permutation(len(x))
        g = geometry.build(x[order], 2)
        projected = [a @ y[order, 1:].ravel() for a in g.basis()]
        for (n, v), u in zip(sizes, projected, strict=True):
            assert n == len(u)
            if n:
                assert v == pytest.approx(np.sqrt(2 * np.mean(u**2)))
            else:
                assert v is None
        assert (len(projected[0]) == 0) == (regime == "tied")
        assert (len(projected[1]) == 0) == (regime in {"tied", "step"})


@pytest.mark.parametrize("family", s.FAMILIES)
def test_schedule_members_and_hidden_states(family):
    a, b, c = s.block(105, family, "pulse")
    assert a.public["b"] == b.public["b"] == c.public["b"]
    assert a.public.keys() == {"a", "b", "query", "sd", "time"}
    assert a.truth["x"][1] == 0 and b.truth["x"][1] > 0
    assert a.truth["z"][1] == b.truth["z"][1] == 0
    assert c.truth["z"][1] > 0
    assert a == next(s.block(105, family, "pulse"))
    for item in s.block(983, family, "unexcited"):
        assert item.truth["x"][1] == item.truth["z"][1] == 0
    assert all(t.truth["x"] == [0, None] for t in s.block(775, family, "tied"))


def test_exact_cascade_check():
    u = np.array([[0, 1.5, -0.3, 0.0, 0.1]])
    h = 0.5
    command, z = s.response("cascade", u, u / 2, h)
    state = [0, 0]
    for j, v in enumerate(command[0, :-1]):

        def ode(t, x, value=v):
            return [value - x[0], x[0] - x[1]]

        state = solve_ivp(ode, [0, h], state, rtol=1e-12, atol=1e-13).y[:, -1]
        assert state[1] == pytest.approx(z[0, j + 1], abs=1e-10)
    with pytest.raises(ValueError):
        s.response("broken", u, u, h)
