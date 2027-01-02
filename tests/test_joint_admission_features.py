import numpy as np
import pytest

from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features
from tests.test_graph_completion_numeric import artificial


def test_curves_compete_even_with_exact_value_at_observed_peak():
    obs = np.array([0.0, -0.3, -0.2, 0.1, 0.9, 0.7, 0.4])
    h = obs.copy()
    h[1] = -0.91
    x = features.capture(obs, h)
    assert not x["captured"] and x["signed_at_peak"] and x["offset"] == 3
    assert features.landmarks(obs) == (4, 1, 6, 1, 4)
    ambiguous = obs.copy()
    ambiguous[1] = -0.90
    assert features.capture(ambiguous, h)["captured"]
    assert not features.capture(1e-6 * obs, h)["informative"]
    blank = features.capture(obs, np.zeros_like(obs))
    assert not blank["captured"] and blank["offset"] is None
    assert features.landmarks(np.array([1])) == (0,) * 5
    with pytest.raises(ValueError):
        features.landmarks(np.array([np.nan]))


def test_measured_curves_zero_loss_and_margin_derivative():
    p, _, _ = artificial(repeated=True)
    ev = Intervals(p.data)
    w = features.Waves(ev)
    x = p.data.data.reference
    info = w.report(p.data, x)
    assert info["captured"] == info["informative"] > 0
    assert info["mse"] < 1e-24 and not features.lost(info, info)
    assert len(info["rows"]) == len(p.data.rows) + len(ev.pairs)
    assert np.allclose(
        w.truth[:27], (x[0, :27] - p.data.data.prior[0, 0]) * w.weight[0]
    )
    a = ev.pairs[0]
    obs = p.data.rows[a.a]["targets"]["position"]
    baseline = p.data.rows[a.b]["targets"]["position"]
    left, right = w.slices[len(p.data.rows) :][:2]
    np.testing.assert_allclose(
        w.truth[left:right],
        np.subtract(obs[1 : a.stop], baseline[1 : a.stop])
        / p.data.data.info["sd"]["position"],
        atol=1e-11,
    )
    rng = np.random.default_rng(482)
    e = rng.normal(size=x.shape)
    j = rng.normal(size=(*x.shape, 3))
    res, mat = w.linearize(e, j)
    assert len(res) == w.size and np.max(res[5::6]) > 0
    for c in range(3):
        step = 1e-6 * j[:, :, c]
        slope = (w.linearize(e + step)[0] - w.linearize(e - step)[0]) / 2e-6
        np.testing.assert_allclose(mat[:, c], slope, atol=2e-9)
    changed = w.report(p.data, np.zeros_like(x))
    assert "shape_regression" in features.lost(info, changed)
    assert any(v.startswith("capture_") for v in features.lost(info, changed))
    with pytest.raises(ValueError):
        features.lost(info, changed | {"design": []})
    with pytest.raises(ValueError):
        w.report(p.data, x[:, :-2])


def test_absolute_features_exist_without_matched_pairs():
    p, _, _ = artificial()
    ev = Intervals(p.data)
    ev.pairs = []
    w = features.Waves(ev)
    assert w.responses is None and w.size == 6 * len(p.data.rows)
    e = 0 * w.weight + p.data.data.reference * 0
    assert np.allclose(w.linearize(e)[0], 0.0)
    with pytest.raises(ValueError):
        w.project(e[:0])
