"""Checks against direct normal densities and the prior blind-study implementation."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from scripts.constructed_assessment import contrasts as c
from scripts.constructed_assessment import models, task
from scripts.ordered_assessment import bank, geometry, ordered, predictive
from tests.test_constructed_task import packet


@pytest.mark.parametrize("width", [0, 2, 4, 10])
def test_gaussian_ratio_with_offset_and_irrelevant_columns(width):
    rng = np.random.default_rng(17)
    mu, L = rng.normal(size=5), rng.normal(size=(5, width))
    if width:
        L[:, 0] = 0
    x = rng.normal(size=(7, 2))
    z = rng.normal(size=(7, 8, 3))
    joint = np.concatenate((np.broadcast_to(x[:, None, :], (7, 8, 2)), z), axis=2)
    den = c.Density.build(mu, L)
    truth = multivariate_normal.logpdf(joint, mean=mu, cov=np.eye(5) + L @ L.T)
    null = multivariate_normal.logpdf(joint, mean=np.zeros(5))
    assert den.score(x, z) == pytest.approx(truth - null, abs=1e-11)
    assert den.score(joint.reshape(-1, 5)) == pytest.approx((truth - null).ravel())
    with pytest.raises(ValueError):
        den.score(x)
    with pytest.raises(ValueError):
        c.Density.build(mu, np.zeros((6, 2)))


@pytest.mark.parametrize("arm", ["broad", "small"])
def test_reference_log_ratios_identical_to_old_code(arm):
    t = task.prepare(packet(), task.settings())
    g = geometry.build(t.d.b, t.d.query)
    menu = models.reference(t, arm)
    rng = np.random.default_rng(9103)
    b = rng.normal(size=len(menu[0].law.mu))
    grid = ordered.Grid(40)
    m = bank.Bank.prepare(t.d, arm)
    test = predictive.Test.prepare(m, g, grid, 0.10)
    old = test.decide(b, *m.issue(t.a), rng)
    table = c.draw(g.basis(), b, {"main": menu}, grid.size, rng)
    out = c.decide(table, menu, grid, 0.10)
    assert out["log_h"] == pytest.approx(old["log_history"], abs=1e-9)
    assert out["log_c"] == pytest.approx(old["log_current"], abs=1e-9)
    assert out["allocations"] <= 40
    assert out["max_history_per_row"] <= 1
    assert c.decide(table, menu[:1], grid, 0.10)["depth"] == 0
    with pytest.raises(ValueError, match="class"):
        c.project(menu[2].law, "C", g.basis())
    alias = replace(menu[1], law=replace(menu[1].law))
    with pytest.raises(ValueError, match="identity"):
        c.draw(g.basis(), b, {"a": menu, "b": (alias,)}, grid.size, rng)


@pytest.mark.parametrize("no_change", [False, True])
def test_no_return_to_common_level_blocks_memory(no_change):
    raw = packet()
    x = np.asarray(raw["b"]["x"])
    x[::2, 1, 1:] = int(not no_change)
    x[1::2, 1, 1:] = 0.0
    raw["b"]["x"] = x.tolist()
    cfg = task.settings() | {"size": 40}
    t = task.prepare(raw, cfg)
    g = geometry.build(t.d.b, t.d.query)
    assert g.dimensions[1] == 0
    menu = models.reference(t, "broad")
    out = c.assess(
        g,
        x[:, 1, 1:].ravel() * 10,
        {"a": menu, "none": ()},
        cfg,
        np.random.default_rng(87),
    )
    assert out["a"]["depth"] == out["energy"]["depth"] == int(not no_change)
    assert out["none"]["depth"] == 0
