"""Recheck independent state and response integration on both feedback graphs."""

import numpy as np
import pytest

from scripts.readout_mesh import resolution as res

pytest.importorskip("casadi")


@pytest.mark.parametrize("key", res.FAMILIES)
def test_recovery(key):
    t = np.linspace(0, 6, 72)
    e = res.Event(t, np.sin(1.91 * t), np.cos(0.91 * t))
    f = res.refit.FAMILIES[key]
    p = f.search.initial(1.55, 1.0, 0.5)
    z = res.replay(key, e, p, 2)
    expect = res.FAMILIES[key].replay(e, p, 2)
    np.testing.assert_allclose(z[:, -1], expect[1:], atol=1.0e-10)
    if key == "cycle":
        np.testing.assert_allclose(
            z, res.cycle.replay(e, p, 2, states=True)[1:], atol=1.0e-10
        )
    y, detail = res.verify(key, e, p)
    assert detail["successive_maxima"][-1] <= 1.0e-5
    np.testing.assert_allclose(y, res.FAMILIES[key].checked(e, p)[0][1:], atol=2.0e-5)
    a = res.assess(key, [e], p)
    assert a["training_nmse"] == pytest.approx(np.mean((e.y[1:] - y) ** 2))
    assert a["selection"]["risk"] >= a["training_nmse"]
    with pytest.raises(ValueError):
        res.assess(key, [res.Event(t, e.u * 0.0, e.y)], p)
