"""Numerical and split checks for the frozen somatic-to-clinical comparison."""

import numpy as np
import pytest

from scripts import deg_bridges as links
from scripts import deg_library as library
from scripts import deg_shapes as s


def fake():
    # Cumulative counts (total, >=1, ..., >=4).
    c = np.tile(np.array([100, 90, 65, 50, 25]), (19, 2, 101, 1))
    f = np.zeros((19, 2, 100, 2, 4))
    f[..., 0, :] = np.array([10, 20, 30, 40])
    return c, f


def test_midpoint_and_mixture():
    x = np.arange(100)
    np.testing.assert_allclose(s.group(x), [*np.arange(27, 85, 5), 89.5])
    assert s.group(x, 100)[-1] == 92
    for args in ((-10, 3), (4, 0), (3, -5)):
        with pytest.raises(ValueError):
            s.mix(*args)
    with pytest.raises(ValueError):
        s.group(x, 93)
    assert s.mix(50, 0)[10] == 1
    assert s.mix(35, 20).sum() == pytest.approx(1)


def test_readouts_and_depletion():
    c, f = fake()
    shapes = links.opportunities(c, f)
    np.testing.assert_allclose(shapes["hit234"], 0.09)
    np.testing.assert_allclose(shapes["band13"], 0.65)
    np.testing.assert_allclose(shapes["contact1"], 0.09)
    np.testing.assert_allclose(shapes["pass4"], 0)
    instant = links.design("stock1", "first", shapes)([45, 15, 0.005])
    assert instant.sum() == pytest.approx(1 - np.exp(-0.45))
    assert np.all(np.diff(instant) < 0)
    # The D2 post-hoc proxy need not equal actual pre-thinning mutation draws.
    assert s.shapes(c, None)["hit2"].shape == (19, 100)
    c[0, 0, 0, 0] = 1
    with pytest.raises(ValueError):
        s.shapes(c, f)
    with pytest.raises(ValueError):
        s.load_panel(None, "unknown")
    with pytest.raises(ValueError):
        links.design("wrong", "unknown", shapes)


def test_closed_bands_and_recovery():
    t = np.arange(100)
    unit = np.exp(-0.5 * ((t + 0.5 - 78) / 17) ** 2)
    exposure = np.full(13, 1e9)
    y = np.rint(s.group(unit) * 2e7)
    result = links.fit("normal", "bell", {}, y, exposure, 12)
    assert result["parameters"] == pytest.approx([78, 17], rel=1e-5)
    y[-1] *= 10
    other = links.fit("normal", "bell", {}, y, exposure, 12)
    assert other["predicted"] == result["predicted"]
    assert other["parameters"] == result["parameters"]
    assert other["europe"] != result["europe"]
    inputs = {"zero": np.zeros((19, 100))}
    assert links.fit("zero", "scale", inputs, y, exposure, 12)["infeasible"]
    with pytest.raises(ValueError):
        links.profile(np.zeros(13), y, exposure, 12)


def test_library_replay_and_lock(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    lock.write_text('{"winner":"reproductive-lag"}')
    monkeypatch.setattr(library.events, "CENTERS", (50,))
    monkeypatch.setattr(library, "cohort", lambda *a: fake()[0][0])
    library.run(tmp_path, lock, 2)
    monkeypatch.setattr(library, "cohort", lambda *a: pytest.fail("Rebuilt"))
    library.run(tmp_path, lock, 2)
    with pytest.raises(ValueError, match="Conflicting"):
        library.run(tmp_path, lock, 3)
