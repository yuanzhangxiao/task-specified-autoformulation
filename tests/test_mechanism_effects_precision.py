"""Cancellation between pathways can dwarf a bounded closed-loop response."""

from dataclasses import replace

import casadi as ca
import numpy as np

from scripts.mechanism_effects import precision, routes, variations
from tests.test_mechanism_effects_variations import linear


def fragile():
    # y'=56y+z, z'=-3600y-64z+u. Closed-loop poles are both -4.
    base = linear([1], [-3600], [1], [[-64]], held=0)
    return replace(base, rhs=base.rhs + ca.vertcat(58 * base.x[0] - base.signals, 0))


def test_substantial_cancellation_is_recovered():
    s = fragile()
    raw = routes.integrate(s, routes.lift(s), 16)
    total = variations.integrate(s, 16).free
    high = precision.integrate(s, 16)
    assert np.max(np.abs(raw["relay"])) > 1e18
    assert np.max(np.abs(raw["full"] - total)) > 1e-3
    np.testing.assert_allclose(high["full"], total, atol=1e-11)
    t = np.r_[np.cumsum(s.delta), 0]
    np.testing.assert_allclose(
        high["full"][0, 0], (1 - (1 + 4 * t) * np.exp(-4 * t)) / 16, atol=1e-9
    )


def test_restarts_and_multiple_inputs_use_independent_impulses():
    base = linear([0.3], [0.1], [1.0], [[-2.0]])
    u = ca.SX.sym("u", 2)
    v = np.ones((2, len(base.delta)))
    s = replace(
        base,
        signals=u,
        rhs=ca.substitute(base.rhs, base.signals, u[0]) + ca.vertcat(0, -u[1]),
        left=v,
        right=v,
        u=("u1", "u2"),
        sizes=np.array([10, 10]),
        start=np.zeros((2, 2)),
    )
    regular = routes.integrate(s, routes.lift(s), 4)
    high = precision.integrate(s, 4)
    for k, a in regular.items():
        np.testing.assert_allclose(a, high[k], atol=1e-13)
        np.testing.assert_allclose(a[:, :, :10], a[:, :, 10:20], atol=1e-13)
