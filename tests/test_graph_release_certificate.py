"""A scientific exclusion must survive roundoff near the actual threshold."""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from scripts.graph_release import certificate as c
from scripts.graph_release import invariant, projection
from tests.test_graph_release_power import _design, law


def test_rational_rounding_below_high_precision_values_including_tiny_priors():
    with localcontext() as ctx:
        ctx.prec = 90
        for w in [Fraction(1), Fraction(1, 9), Fraction(1, 1 << 300)]:
            for x in [Fraction(z, 3) for z in [-800, -141, -1, 0, 1, 11, 500, 2000]]:
                q = c.weighted_lower(w, x)
                actual = (
                    (Decimal(x.numerator) / x.denominator).exp()
                    * Decimal(w.numerator)
                    / w.denominator
                )
                reported = Decimal(q.numerator) / q.denominator
                assert 0 <= reported <= min(actual, Decimal(c.MAX_E))
                if Decimal("1e-35") < actual < c.MAX_E and x >= -15:
                    assert (actual - reported) / actual < Decimal("1e-20")
        for k, w in zip([1, 2, 3], c.lower_weights((1, 2, 3)), strict=True):
            scale = Decimal(2) ** (-Decimal(k) / 2)
            val = (
                Decimal("0.9")
                * scale
                / sum(Decimal(2) ** (-Decimal(t) / 2) for t in (1, 2, 3))
            )
            assert Decimal(w.numerator) / w.denominator <= val
    with pytest.raises(ValueError):
        c.weighted_lower(Fraction(-1), Fraction(9))


def test_conservative_under_extreme_scale_and_step_change():
    v = np.full(12, 10000.000000000004)
    group = np.tile([0, 1], 6)
    readings = c.Readings(v, v[None, :], np.full(12, 1e-12), (0,))
    assert readings.resolution() > 1 and c.gaussian(readings, group, 0) <= 1
    delta = np.repeat([-2.0, 2.0], 6)
    moderate = c.Readings(v + delta, np.stack([v, v + delta]), np.ones(12), (0, 3))
    assert c.gaussian(moderate, group, 0) > 40


def test_mixture_matches_numerical_marginal_away_from_boundaries():
    rng = np.random.default_rng(3)
    y = rng.normal(size=12)
    m = rng.normal(size=(4, 12))
    cts = (1, 4, 6, 7)
    g = np.tile([1, 2], 6)
    r = c.Readings(y, m, np.ones(len(y)), cts)
    mix = projection.Mixture(
        np.vstack([m, np.tile(m[1], (5, 1))]),
        np.log(np.r_[list(map(float, c.lower_weights(cts))), np.repeat(0.02, 5)]),
        np.r_[np.ones(4), 1.25, 2, 4, 8, 16],
    )
    a = float(c.gaussian(r, g, 1))
    assert a == pytest.approx(np.exp(invariant.marginal(mix, g, y)[0]), rel=1e-12)
    assert c.gaussian(r, np.arange(12), 1) == 1
    with pytest.raises(ValueError):
        c.gaussian(r, g, 12)


def test_sign_accepts_only_disjoint_strict_tails():
    x = np.tile([-1.0, 1.0], 6)
    d = _design(x)
    env = c.power.causal_assess.EqualityEnvelope(d, {"y": 1.0})
    plan = c.power.prepare(d, env, law(x), np.zeros(12, int), 0.025)
    data = c.Readings(x, x[None, :], np.ones(12), (0,))
    assert c.positive(data, plan)
    x[0] = x[1]
    assert not c.positive(data, plan)
