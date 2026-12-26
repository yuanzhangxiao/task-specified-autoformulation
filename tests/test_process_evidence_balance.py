"""Integral nomination uses training moments without joining trajectories."""

from dataclasses import replace

import numpy as np

from scripts.process_evidence import balance
from tests.test_process_evidence_coordinates import varying


def test_nonnegative_partial_regression_and_collinearity():
    rng = np.random.default_rng(82)
    m = rng.normal(size=(40, 4))
    coef = [-0.3, 1.9, 3.0, 0.0]
    loss, p = balance.screen(m[:, :2], m[:, 2:], m @ coef)
    assert loss < 1.0e-23
    np.testing.assert_allclose(
        [p["rate"], p["response"], p["return"], p["third"]], coef, atol=1e-9
    )
    assert balance.screen(m[:, [1, 1]], m[:, 2:], m @ coef) is None
    assert balance.screen(m[:, :2], m[:, 2:], np.zeros(40)) is None


def test_cannot_cross_event_boundaries_and_screen_is_reproducible():
    win = balance.Windows.build(np.array([12, 7]))
    assert not ((win.left < 12) & (win.right >= 12)).any()
    np.testing.assert_array_equal(win.sum(np.ones(19)), win.steps)
    b, _, d = varying()
    rows, n = balance.shortlist(b, d, "u1", "y1")
    assert rows and n == 50 * 8 * 4
    for _, spec, starts in rows:
        for p in starts:
            spec.check(p)
    assert balance.shortlist(b, d, "u1", "y1") == (rows, n)
    m = d.mesh.batch
    flat = replace(m, left=m.left * 0, right=m.right * 0)
    assert balance.shortlist(
        b, replace(d, mesh=replace(d.mesh, batch=flat)), "u1", "y1"
    ) == ([], 0)
