"""Check the argument ranking against independent projections and ODE observations."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.open_expansion import formula
from scripts.shape_arguments import screen


def _data():
    rng = np.random.default_rng(32155)
    raw = rng.normal(size=(610, 4))
    coords = dict(zip(("east", "height", "load", "wind"), np.tanh(raw).T, strict=True))
    n = np.column_stack([np.ones(len(raw)), raw, raw[:, 0]])
    w = rng.uniform(0.5, 1.5, len(raw))
    return coords, n, w


def test_weighted_score_agrees_with_direct_refit():
    coords, n, w = _data()
    target = 2 * np.cos(2 * coords["load"] * coords["wind"]) + n[:, 2]
    d = screen.Evidence.make(coords, target, n, w)
    cols = [np.exp(coords["east"]), np.sin(coords["height"]), target]

    def loss(a):
        b = np.linalg.lstsq(a * w[:, None], target * w, rcond=None)[0]
        return np.sum(((target - a @ b) * w) ** 2)

    expected = [1 - loss(np.column_stack((n, z))) / loss(n) for z in cols]
    np.testing.assert_allclose(d.scores(np.asarray(cols)), expected, atol=2e-13)
    assert d.scores(n.T).max() < 0
    with pytest.raises(ValueError):
        d.scores(w)


@pytest.mark.parametrize(
    ("arg", "theta"),
    [
        (screen.SUM, [3, -1.5]),
        (screen.PRODUCT, [-1.5]),
        ("A*X**2+B*Y**2", [0.75, -1.5]),
        (screen.RATIOS[0], [3, 1.5]),
        (screen.RATIOS[1], [-3, 0.75]),
        (screen.INTERACTION, [1.5, -3, 3]),
    ],
)
def test_unknown_drivers_beyond_two_and_affine_invariance(arg, theta):
    coords, n, w = _data()
    t = formula.compile_form(arg).values(coords["east"], coords["load"], theta)
    target = np.tanh(t)
    for y in (target, 42 - 1.7 * target + 0.5 * n[:, 2]):
        d = screen.Evidence.make(coords, y, n, w)
        best = screen.rank_pairs(d, "tanh(T)")[0]
        assert best["pair"] == ["east", "load"]
        assert len(best["ranking"]) == 18 and best["resolved"]
        assert best["ranking"][0]["template"] == arg
        assert best["ranking"][0]["score"] == pytest.approx(1)


def test_operator_coefficient_avoids_capture_and_bad_probes_are_isolated():
    coords, n, w = _data()
    d = screen.Evidence.make(coords, np.sin(coords["east"]), n, w)
    b = screen.Bank.make(d, ("east", "load"))
    rank = b.rank("log(1+C*T**2)")
    assert len(rank["ranking"]) == 17
    assert not any(r["template"] == screen.INTERACTION for r in rank["ranking"])
    assert any(0 < r["informative"] < r["probes"] for r in rank["ranking"])
    with pytest.raises(ValueError):
        b.rank("os.system(T)")
    with pytest.raises(ValueError):
        screen.Bank.make(d, ("load", "load"))
    bad = b.rank("log(-1-T**2)")
    assert not bad["resolved"]
    assert all(r["score"] is None for r in bad["ranking"])


def test_linear_parent_unresolved_and_invalid_arrays():
    coords, n, w = _data()
    d = screen.Evidence.make(coords, 10 * n[:, 3] - 2, n, w)
    assert not d.informative
    assert not screen.Bank.make(d, ("east", "height")).rank("cos(T)")["resolved"]
    with pytest.raises(ValueError):
        screen.Evidence.make(coords, n[:, 0], n, -w)
    with pytest.raises(ValueError):
        screen.Evidence.make(coords, n[:, 0], n, w[:-1])


@pytest.mark.parametrize("decay", [0, 1e-9, 0.81, 3.5])
def test_intervals_on_uneven_time_grid_and_relabeling(decay):
    # Independent quadrature on events of differing lengths with nonzero starts.
    rng = np.random.default_rng(432)
    q, w = np.polynomial.legendre.leggauss(12)
    t = (q + 1) / 2
    slots = {
        k: {"center": a, "scale": s} for k, a, s in [("flux", 7, 2), ("angle", -3, 1)]
    }
    rows = []
    for length in range(30, 50, 3):
        knots = np.cumsum(rng.uniform(0.025, 0.25, length))
        values = rng.uniform(-1, 1, (2, length))
        levels = values[:, :-1, None] + np.diff(values, axis=1)[:, :, None] * t
        x, y = np.tanh(levels)
        force = 0.4 + 0.2 * levels[0] + np.tanh(3 * x * y)
        trace = [rng.uniform(-2, 3)]
        for h, r in zip(np.diff(knots), force, strict=True):
            trace.append(
                np.exp(-decay * h) * trace[-1]
                + 0.5 * h * w @ (np.exp(-decay * h * (1 - t)) * r)
            )
        rows.append(
            {
                "inputs": {"flux": 7 + 2 * values[0], "angle": -3 + values[1]},
                "targets": {"voltage": trace},
                "time": knots,
            }
        )
    data = screen.intervals(rows, "voltage", slots, decay)
    arg = screen.Bank.make(data, tuple(slots)).rank("tanh(T)")["ranking"][0]
    assert arg["template"] == screen.PRODUCT
    rows[0]["time"][1] = rows[0]["time"][0]
    with pytest.raises(ValueError):
        screen.intervals(rows, "voltage", slots, decay)
