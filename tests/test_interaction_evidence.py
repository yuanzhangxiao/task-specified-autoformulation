"""Rollout information absent from one-coordinate error summaries."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.interaction_evidence import evidence as ev
from scripts.interaction_evidence import responses
from scripts.shape_screen import diagnose, flow
from tests.test_shape_screen_flow import example


def cancellation(second=False):
    """Six experiments with exactly equal separate means and RMS for both laws."""
    x, y = np.array(list(product((-1, 1), (-1, 0, 1)))).T
    h = np.sqrt(3) * x * (y**2 - 2 / 3) if second else x * y
    levels = np.c_[x, y]
    cols = np.column_stack([np.prod(levels[:, t], axis=1) for t in ev.powers(2)])
    return ev.Panel(("x", "y"), levels, (1,) * 6, 1, h, levels, cols)


def test_joint_scores_separate_equal_marginal_summaries():
    expected = ([1, 0, 0], [0, 0, 1])
    for i, desired in enumerate(expected):
        p = cancellation(i)
        assert np.linalg.norm(p.residual) == pytest.approx(2)
        for v in p.levels.T:
            for level in np.unique(v):
                assert p.residual[v == level].mean() == pytest.approx(0, abs=1e-12)
        d = ev.describe(p)
        assert d["signed"]["two"] == [[["x", "y"], desired]]
        u = d["profiles"]["two"]
        assert np.sum(u["sample_counts"]) == 6
        assert u["relative_rate"][3][3] is None
        assert u["omission_gain"] > 0


def test_projection_handles_no_free_gains_or_no_missing_effect():
    p = cancellation()
    assert ev.describe(replace(p, residual=3.1 * p.gains[:, 0]))["status"].startswith(
        "no"
    )
    q = replace(p, gains=np.zeros((6, 0)), sizes=(6,))
    assert ev.describe(q)["profiles"]["two"]["omission_gain"] is None
    with pytest.raises(ValueError):
        replace(p, sizes=(5,))
    with pytest.raises(ValueError):
        replace(p, names=("x", "x"))
    with pytest.raises(ValueError):
        replace(p, residual=np.full(6, np.nan))


def test_scalar_score_is_reduction_in_actual_rollout_loss():
    box = positive.make("product")
    p = responses.terminal(box)
    assert p.names[:2] == ("u", "v")
    r, d = ev.projection(p)
    j = ev.powers(3).index((0, 1))
    np.testing.assert_allclose(r, 0.9 * d[:, j], atol=1e-7)
    assert ev.alignment(r, d)[j] == pytest.approx(1)
    x = np.column_stack([p.gains, p.columns[:, j]])
    theta = np.linalg.lstsq(x, p.residual, rcond=None)[0]
    assert theta[-1] == pytest.approx(0.9, abs=1e-6)
    assert ev.describe(responses.terminal(positive.make("linear")))[
        "status"
    ].startswith("no")
    box["patterns"]["training_residual_rms"] = 3
    with pytest.raises(ValueError, match="summary"):
        responses.terminal(box)


def test_coupled_rollout_columns_match_separate_ode_solver():
    law = example()
    base, levels, _ = flow.simulate(law, 3, theta=np.zeros(2))
    observed = [v + np.array([0.3, -0.5]) for v in base]
    scale = np.array([0.1, 1.2])
    p = responses.coupled(law, 0, 3, observed, scale, {"d": "w", "v": "u"})
    assert p.names == ("d", "v")
    ids = [ev.powers(2).index(t) for t in [(1,), (0,), (1, 1), (0, 1), (0, 0)]]
    _, jac, _ = flow.simulate(law, 3, 0, flow.slots(law, levels))
    np.testing.assert_allclose(
        p.columns[:, ids], diagnose._weight(jac, scale)[:, :5] / np.sqrt(2), atol=1e-10
    )
    assert p.sizes == (6, 4)
    assert p.residual[0] == pytest.approx(0.3 / 0.1 / np.sqrt(12))
    assert p.residual[1] == pytest.approx(-0.5 / 1.2 / np.sqrt(12))
    with pytest.raises(ValueError, match="Ambiguous"):
        responses.coupled(law, 0, 3, observed, scale, {"a": "u", "b": "u"})
    with pytest.raises(ValueError, match="positive"):
        responses.coupled(law, 0, 3, observed, np.zeros(2), {})
