"""Independent verification of hidden memory ranges and causal separation."""

from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.graph_diagnosis import support
from scripts.orion_feedback.data import Event


def test_interval_extrema_cover_reversals_away_from_knots():
    t = np.array([0.0, 0.06, 0.18, 0.48, 0.87, 1.0])
    u = np.array([0.0, 1.0, 0.2, -0.4, 0.3, 0.1])
    lo, hi = support.extrema(t, u)
    z = np.zeros(len(support.RATES))
    interior = 0
    for k, (a, b) in enumerate(pairwise(t)):
        ts = np.linspace(a, b, 4001)
        raw = solve_ivp(
            lambda s, v: np.array(support.RATES) * (np.interp(s, t, u) - v),
            (a, b),
            z,
            t_eval=ts,
            rtol=1e-12,
            atol=1e-14,
        )
        z = raw.y[:, -1]
        data = np.c_[np.interp(ts, t, u), raw.y.T, np.zeros(len(ts))]
        for f, (p, q) in enumerate(support.features()):
            y = data[:, p] - data[:, q]
            assert lo[k, f] <= min(y) + 1e-10 and hi[k, f] >= max(y) - 1e-10
            assert lo[k, f] == pytest.approx(min(y), abs=2e-6)
            assert hi[k, f] == pytest.approx(max(y), abs=2e-6)
            interior += int(y.argmax() not in (0, len(ts) - 1))
    assert interior > 4


def test_support_only_uses_commands_and_changes_under_sustained_drive():
    t = np.linspace(0.0, 10.0, 101)
    rows = [
        Event(t, w * ((t > 2.0) & (t <= 3.0)), np.zeros_like(t)) for w in (-1.0, 1.0)
    ]
    plan = support.fit(rows)
    for e in rows:
        e.y[:] = np.nan
        assert support.evaluate(plan, t, e.u)["outside"] == 0
    assert plan == support.fit(rows[::-1])
    query = np.where(t > 2.0, 0.95, 0.0)
    new = support.evaluate(plan, t, query)
    assert new["outside"] and new["lower_nmse"] > 0.2
    assert "filter" in new["worst"]["feature"]
    changed = support.fit([Event(e.t * 4 + 2, e.u * 3 - 1, e.y) for e in rows])
    assert support.evaluate(changed, t * 4 + 2, query * 3 - 1)[
        "lower_nmse"
    ] == pytest.approx(new["lower_nmse"])
    with pytest.raises(ValueError):
        support.evaluate(plan, t[::-1], query)
    with pytest.raises(ValueError):
        support.fit([Event(t, np.zeros_like(t), query)])


def test_response_bound_matches_piecewise_constant_source():
    z = np.array([[0.0, 1.0], [1.0, 0.0]])
    dt = np.array([0.05, 0.07])
    a, b = np.exp(-support.RESPONSE_RATE * dt)
    gain = 1 / (1 + support.WIDTH**2)
    expected = np.array([(1 - b) ** 2, (1 - a) ** 2 * (1 + b * b)]) * gain**2 / 2
    np.testing.assert_allclose(support._response(dt, z), expected)
