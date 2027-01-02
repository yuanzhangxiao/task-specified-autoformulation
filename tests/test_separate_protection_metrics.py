import numpy as np
import pytest

from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features
from scripts.separate_protection import metrics
from scripts.separate_protection.landmarks import _pick, windows
from tests.test_graph_completion_numeric import artificial


def setup():
    t = artificial()[0].data
    ev = Intervals(t)
    truth = t.data.reference
    return t, ev, truth


def test_component_loss_with_better_totals():
    t, ev, truth = setup()
    p = np.repeat([1.0, -1.0] * 3, t.data.mesh.batch.sizes)[None, :]
    old = truth + (0.1 + p) / t.data.mesh.weight[:, None]
    new = truth + (0.2 + 0.2 * p) / t.data.mesh.weight[:, None]
    anchor = metrics.Anchor.build(ev, old)
    x = anchor.describe()
    values, bad = anchor.inspect(new, anchor.marks.w.report(t, new))
    table = dict(zip(x["names"], values, strict=True))
    assert table["nmse/0"] == pytest.approx(0.08)
    assert table["clock_mean/0"] == pytest.approx(0.04)
    assert table["response/0"] == pytest.approx(0.16)
    assert "clock_mean/0" in bad and "start_mean/0" in bad
    assert "nmse/0" not in bad
    assert anchor.inspect(old, anchor.captures)[1] == []
    assert "axis_u2/0" in table and "axis_u1/0" not in table


def test_exact_support_and_no_silent_effect_credit():
    t, ev, truth = setup()
    start = metrics.Anchor.build(ev, truth)
    assert start.scores.max() < 1e-23
    assert start.timely.any()
    with pytest.raises(ValueError):
        start.inspect(truth, {"design": []})
    with pytest.raises(ValueError):
        start.inspect(truth[:, 1:], start.captures)
    with pytest.raises(ValueError):
        metrics.band("a", np.inf)
    assert metrics.band("nmse", 2) == 2e-10
    assert metrics.band("level_shape", 2) == 0.02
    assert metrics.band("event", 2) == pytest.approx(0.1)
    ev.pairs = []
    with pytest.raises(ValueError, match="clean"):
        metrics.Anchor.build(ev, truth)
    # Suppress the first matched response only.
    size = t.data.mesh.batch.sizes[0]
    rows = [r.copy() for r in t.rows]
    rows[1]["targets"] = rows[0]["targets"]
    t2 = type(t).prepare(t.brief, rows)
    z = t2.data.reference
    c = metrics.Anchor.build(Intervals(t2), z)
    noisy = z.copy()
    noisy[:, 2 * size - 1] += 0.011 / t2.data.mesh.weight[0]
    assert "quiet_u2/0/0" in c.inspect(noisy, c.marks.w.report(t2, noisy))[1]


def test_separate_derivatives_and_timing():
    t, ev, truth = setup()
    rng = np.random.default_rng(19)
    origin = metrics.Anchor.build(ev, truth)
    e = rng.normal(size=truth.shape)
    j = rng.normal(size=(*truth.shape, 3))
    r, d = origin.linearize(e, j)
    assert d.shape == (origin.width, j.shape[-1])
    assert r[-origin.timely.sum() :].max() > 0
    for c in range(3):
        left, right = [
            origin.linearize(e + sign * 1e-6 * j[:, :, c], j)[0] for sign in (-1, 1)
        ]
        np.testing.assert_allclose(d[:, c], (right - left) / 2e-6, atol=2e-8)
    changed = truth + e / t.data.mesh.weight[:, None]
    _, why = origin.inspect(changed, origin.marks.w.report(t, changed))
    assert any(k.startswith("time/") for k in why)


def test_set_valued_timing_keeps_lobes_separate():
    _, ev, _ = setup()
    w = features.Waves(ev)
    w.truth[:] = 0.0
    w.truth[:10] = [1, 0.7, 0.7, 0.8, 0.8, -0.99, 0.01, 0, 1, 0]
    w.dominant[0] = 0
    assert windows(w)[:10].tolist() == [1, 1, 0, 0, 0, -1, 0, 0, 1, 0]
    assert _pick(abs(w.truth), w)[0] == 0
    w.truth[w.slices[1] - 1] = -1.0
    w.truth[w.slices[1]] = -1e-5
    assert windows(w)[w.slices[1]] == 0
