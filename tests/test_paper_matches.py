"""Checks on window selection and the fixed-feedback comparison."""

import numpy as np
import pytest

from scripts.paper_evidence import device, response, windows


def test_summary_separates_decay_and_mechanism():
    r = response.Readout(0.7, 0, 1, 0, (1,))
    t = np.arange(7)
    y = np.zeros(7)
    z = np.exp(-0.7 * (t - 4))
    z[:4] = 0
    s = device.summarize(t, y, z, 2, r)
    assert s["final_error_from_past"] == pytest.approx(z[-1])
    assert s["final_error_from_last_third"] == pytest.approx(0.0)
    assert s["nmse"] == pytest.approx(np.mean(z[1:] ** 2) / 4)
    assert s["last_share"] == pytest.approx((z[-2:] ** 2).sum() / (z**2).sum())
    with pytest.raises(ValueError):
        device.summarize(t, y, z + 1, 2, r)
    with pytest.raises(ValueError):
        device.summarize(t[1:], y[1:], z[1:], 2, r)


def test_four_endpoints_with_zero_decay():
    obs = response.Readout(0, 0, 1, 0, (4,))
    x = np.zeros((20, 4, 1))
    b = windows.compare(obs, 0.1, x, x + 0.1, [[1, 6], [2, 1]])
    assert b["weight"] == pytest.approx(2.0)
    assert b["drive_gap_limit"] == pytest.approx(0.4)
    assert b["endpoint_bound"] == pytest.approx((6 - 0.8) / 4)
    for h in (x[1:], x * np.nan):
        with pytest.raises(ValueError):
            windows.compare(obs, 0.1, x, h, [[1, 6], [2, 1]])


def test_new_readout_cannot_beat_conditional_bound():
    rng = np.random.default_rng(3)
    for decay in (0.1, 1.0, 3.0):
        h = rng.normal(size=(2, 20, 4, 3))
        # Perturb a trajectory and use a different nonlinear function with
        # the same global sensitivity.
        h[1] = h[0] + 0.05 * h[1]
        obs = response.Readout(decay, 0.1, 2, 4, (-3, 4, 0))
        first = rng.normal(size=2)
        last = first.copy()
        rho, w = response.rk4_weights(decay, 0.2)
        for j in range(h.shape[1]):
            last = rho * last + (5 * np.sin(2 * h[:, j, :, 1])) @ w
        y = np.c_[first, last]
        assert windows.compare(obs, 0.2, *h, y)["endpoint_bound"] == 0
        shifted = y + np.array([[3, -3], [-3, 3]])
        bound = windows.compare(obs, 0.2, *h, shifted)["endpoint_bound"]
        assert 0 < bound <= 3


def test_window_matching_never_uses_the_output():
    t = np.arange(5.0)
    obs = response.Readout(0.1, 1, 1, 1, (2,))
    rows = {
        k: {"time": t, "event": k, "hidden": (t + i)[:, None], "measured": t}
        for i, k in enumerate(["train_a", "train_b", "test_a"])
    }
    stages = {k: np.zeros((4, 4, 1)) for k in rows}

    def best():
        return list(windows.comparisons(rows, stages, obs, 1, 2))

    events = best()
    assert len(events) == 6
    assert all(
        x["query"] != x["match"] and x["match"].startswith("train") for x in events
    )
    assert events[0]["match"] == "train_a" and events[0]["match_start"] == 2
    for k, r in enumerate(rows.values()):
        r["measured"] = (-20 - k) * t
    assert [(x["match"], x["match_start"]) for x in events] == [
        (x["match"], x["match_start"]) for x in best()
    ]
    with pytest.raises(ValueError):
        windows.nearest({"short": t[:1, None]}, t[:, None])
    with pytest.raises(ValueError):
        windows.nearest({"flat": t}, t[:, None])
    with pytest.raises(ValueError):
        list(windows.comparisons(rows, stages, obs, 1, 3))
