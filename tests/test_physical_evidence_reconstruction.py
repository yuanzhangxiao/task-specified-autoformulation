"""Only available samples can reconstruct a measured variable."""

import numpy as np
import pytest

from scripts.physical_evidence import reconstruction as recon


def test_uses_strictly_backward_window_on_irregular_grids():
    t = np.array([0, 1, 3, 4, 8, 10.0])
    v = t**2
    assert recon.changes(t, v, 2) == pytest.approx([0, 1, 3, 5, 11, 14])
    for k in recon.LAGS:
        assert recon.changes(t + 40, v, k) == pytest.approx(recon.changes(t, v, k))
        for j in range(2, len(t)):
            changed = v.copy()
            changed[j:] = -1000
            assert recon.changes(t, changed, k)[:j] == pytest.approx(
                recon.changes(t[:j], v[:j], k)
            )
    for time, signal, lag in [(v, v, 0), (v, v[1:], 1), (-v, t, 2), (v, v * np.nan, 2)]:
        with pytest.raises(ValueError):
            recon.changes(time, signal, lag)


def test_no_cross_event_difference_and_no_bias_from_labels_or_units():
    t = np.tile([0.0, 0.5, 1.2, 2.5], 2)
    u = np.exp(t * 0.25) * np.repeat([1.0, -1.0], 4)
    x = np.column_stack((t, np.exp(t), u, t))
    m, skipped = recon.menu(x, [4, 4])
    assert skipped == [1, 2]
    assert m[0, "log", 2] == pytest.approx([0, 1, 1, 1, 0, 1, 1, 1])
    y = x[:, [0, 3, 2, 1]].copy()
    y[:, 3] *= -3.5
    y[4:, 3] *= 2
    y[:4, 3] *= 7
    y = y[[*range(4, 8), *range(4)]]
    q, skipped = recon.menu(y, [4, 4])
    assert skipped == [0, 1]
    for lag in recon.LAGS:
        assert q[2, "log", lag] == pytest.approx(np.roll(m[0, "log", lag], 4))
        assert q[1, "raw", lag][4] == 0
    with pytest.raises(ValueError):
        recon.menu(x, [2, 2])


def test_reconstruction_and_sensor_can_agree_or_disagree_independently():
    f = np.tile(np.arange(5.0), 3)
    first = f == 0
    pilot, main = list(range(5)), list(range(5, 15))
    y = 2 * f + 0.5
    z = 0.1 - 3 * f
    a = recon.score(f, y, z, pilot, main, first, 0.25)
    for key in ("state", "sensor", "excluding_starts", "pilot_transfer"):
        assert a[key] == pytest.approx(0.0, abs=1e-10)
    b = recon.score(f, y + first, z, pilot, main, first, 0.25)
    assert b["sensor"] > b["excluding_starts"] > 0
    assert b["state"] < 1e-10
    c = recon.score(f, y, z**2, pilot, main, first, 0.25)
    assert c["sensor"] < 1e-10 and c["state"] > 0.1
    with pytest.raises(ValueError):
        recon.score(f, y, z, [6], main, first, 1.0)
