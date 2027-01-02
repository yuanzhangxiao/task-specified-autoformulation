from dataclasses import replace

import numpy as np
import pytest

from scripts.independent_verifier.training import Training
from scripts.information_revision.intervals import Intervals
from scripts.separate_protection import projections as p
from tests.test_graph_completion_numeric import artificial


def test_mean_identity_and_opposing_changes():
    t = artificial()[0].data
    x = p.Layout(Intervals(t))
    assert [(a.role, len(a.pairs)) for a in x.axes] == [("u2", 3)]
    shared = np.full((*x.shape, 1), 0.5)
    contrast = np.repeat([1.0, -1.0] * 3, x.sizes).reshape(shared.shape)
    scores = dict(x.scores(shared + contrast))
    assert scores["nmse"][0, 0] == pytest.approx(1.25)
    assert scores["start_mean"][0, 0] == pytest.approx(0.25)
    assert scores["start_variation"][0, 0] == pytest.approx(1.0)
    assert scores["axis_u2"][0, 0] == pytest.approx(4.0)
    changed = dict(x.scores(2 * shared + 0.25 * contrast))
    assert changed["nmse"] < scores["nmse"]
    assert changed["axis_u2"] < scores["axis_u2"]
    assert changed["clock_mean"] > scores["clock_mean"]
    with pytest.raises(ValueError, match="knot"):
        dict(x.scores(shared.squeeze()))


def test_no_imputation_for_unmatched_clocks_and_covariates():
    t = artificial()[0].data
    short = t.rows[0]
    row = short | {
        "time": short["time"][:6],
        **{
            section: {k: v[:6] for k, v in short[section].items()}
            for section in ("targets", "inputs", "auxiliaries")
        },
    }
    sub = Training.prepare(t.brief, [row, *t.rows[1:]])
    x = p.Layout(Intervals(sub))
    assert x.axes[0].pairs == ((2, 3), (4, 5))
    e = np.zeros((*x.shape, 1))
    e[0, :5] = 3
    result = dict(x.scores(e))
    assert result["clock_mean"][0, 0] == pytest.approx(1.5)
    assert result["clock_variation"][0, 0] == 0
    other = list(t.rows)
    other[4] = other[4] | {"covariates": {"mass": 2.0}}
    assert [4] in p._groups(replace(t, rows=other), match=True)
    with pytest.raises(ValueError):
        p.Means.build([[0], [0]], np.array([1, 1]))
    with pytest.raises(ValueError):
        p.mean_rows(e, np.array([0]))


def test_half_gradients_and_zero_effects():
    t = artificial()[0].data
    ev = Intervals(t)
    # Measured silence is not included in the earlier contrast menu.
    ev.pairs = []
    x = p.Layout(ev)
    data = np.random.default_rng(4).normal(size=(*x.shape, 2))
    scores = dict(x.scores(data))
    assert "axis_u2" in scores
    minus, plus = [
        dict(x.scores(data[:, :, :1] + step * data[:, :, 1:]))
        for step in (-1e-6, 1e-6)
    ]
    for key, val in scores.items():
        np.testing.assert_allclose(
            val[:, 1:2], (plus[key] - minus[key]) / 4e-6, atol=1e-8
        )
