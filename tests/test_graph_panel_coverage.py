"""A request-side diagnostic must be causal and independent of display units."""

import numpy as np
import pytest

from scripts.graph_panel.coverage import between, coverage, extent, mix


def event(values, scale=1.0, origin=0.0, duration=1.0, key="force"):
    t = np.arange(len(values)) * duration
    return {
        "inputs": {key: (np.array(values) * scale + origin).tolist()},
        "time": t.tolist(),
    }


def test_held_level_seen_but_sustained_history_new():
    def demo(**kw):
        x = event([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], **kw)
        y = event([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], **kw)
        h = extent([x])
        assert np.allclose(coverage(h, x), 1.0)
        assert coverage(h, y)[-1] < 0.5
        assert coverage(h, y)[1] == pytest.approx(1.0)
        z = event([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], **kw)
        np.testing.assert_allclose(coverage(h, y)[:4], coverage(h, z)[:4])
        return coverage(h, y)

    np.testing.assert_allclose(
        demo(), demo(scale=-1.7, origin=23.0, duration=6.0, key="Force2")
    )


def test_unexcited_input_and_no_command_have_different_meanings():
    z = event([0.0, 0.0, 0.0])
    h = extent([z])
    assert np.array_equal(coverage(h, event([0.0, 1.0, 1.0])), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Different external"):
        coverage(h, event([0.0, 0.0, 1.0], key="v"))
    z["inputs"] = {}
    assert (coverage(extent([z]), z) == 1.0).all()
    with pytest.raises(ValueError):
        extent([])


def test_midpoint_identity_and_indeterminate_normalization():
    a = {"u": [1, 1, 7], "x": [2, 3, 4]}
    b = {"u": [1, 4, 7], "x": [2, 5, 9]}
    obs = {"u": [1, 2, 5], "x": [2, 2, 7]}
    scales = {"u": 2.5, "x": 0.5}
    mid = mix(a, b, 0.5)
    worst = between(a, b, scales) / 4
    assert between(mid, a, scales) == pytest.approx(worst)
    assert between(mid, b, scales) == pytest.approx(worst)
    assert between(mid, obs, scales) == pytest.approx(
        (between(a, obs, scales) + between(b, obs, scales)) / 2 - worst
    )
    assert mix(a, b, [0.0, 1.0, 0.0]) == {"u": [1.0, 1.0, 7.0], "x": [2.0, 3.0, 9.0]}
    assert between(a, b, scales | {"u": 0.0}) is None
    with pytest.raises(ValueError):
        mix(a, b | {"x": [5.0, 2.0, 3.0]}, 0.5)
    with pytest.raises(ValueError):
        mix(a, b, 1.1)
