"""The projection resets, integrates ramps, and preserves each port sign."""

import numpy as np
import pytest

from scripts.automatic_graphs import conditional as c
from scripts.automatic_graphs import ports
from tests.test_automatic_graphs_ports import sample


def test_interval_system_resets_and_integrates_affine_input():
    h = np.array([0.1, 0.3, 0.7, 1.0e-7, 0.5])
    init = np.array([True, False, False, True, False])
    a = np.array([0.0, 0.1, 0.4, 0.0, 1.0e-7])
    x, y = c.transitions(h, init, 2.0, a[:, None], (a + h)[:, None])
    assert x[:, 0] == pytest.approx(np.exp(-2 * a))
    assert y[:, 1] == pytest.approx(
        (a + h) * 0.5 + np.expm1(-2 * (a + h)) * 0.25, abs=1e-13
    )
    assert x[3, 1] == 0.0


def test_projection_matches_an_exact_linear_balance():
    d, rows = sample()
    ds = ports.design(d, rows)
    g = ports.Graph((0,), (1,), (0,), None, None, "depletion")
    cache = c.basis(
        c.data(ds, rows),
        {"slope": 0.4, "source_rate": 1.0, "exchange_rate": 2.0, "feedback_rate": 1.0},
    )
    a = c._matrix(g, cache)
    cache["delta"] = a @ np.ones(a.shape[1])
    loss, _, coefs = c.linear(g, cache)
    assert loss < 1e-15 and coefs["coupling"] >= 0 and coefs["outflow"] >= 0
    for test in ports.graphs(ds):
        params = next(c.grid(test))
        loss, _, coefs = c.linear(test, c.basis(c.data(ds, rows), params))
        assert np.isfinite(loss)
        assert (
            coefs["outflow"] >= 0
            and coefs.get("coupling", coefs.get("exchange_scale")) >= 0
        )
        assert sorted(test.parameters()) == sorted(params | coefs)
