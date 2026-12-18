import numpy as np
import pytest

from autoformalism.research.paired_levels import assess, decompose


def test_orthogonal_components():
    y = np.array([[0.0, 2.0, 1.0], [1.0, 2.0, 4.0]])
    for e in [np.array([[3.0, 5.0, 8.0], [3.0, 5.0, 8.0]]), y, y[::-1], -y]:
        d = decompose(y, y + e)
        assert d["level_rmse"] ** 2 == pytest.approx(
            d["common_rmse"] ** 2 + d["change_rmse"] ** 2 / 4
        )
        assert d["relative_change_rmse"] == pytest.approx(
            np.linalg.norm(e[0] - e[1]) / np.linalg.norm(y[0] - y[1])
        )
    assert decompose(y, y + np.array([2, 3, 4]))["common_share"] == pytest.approx(1)
    assert decompose(y, y + np.array([[2], [-2]]))["common_share"] == 0


def test_zero_scale():
    y = np.zeros((2, 3))
    d = decompose(y, y)
    for key in (
        "relative_change_rmse",
        "relative_level_rmse",
        "common_share",
        "error_correlation",
    ):
        assert d[key] is None
    assert d["level_rmse"] == 0
    for bad in (np.ones(3), np.ones((2, 0)), np.full(y.shape, np.inf)):
        with pytest.raises(ValueError):
            decompose(bad, bad)


def test_score_secondary_channel_at_observed_primary_peak_only_after_onset():
    records = [
        {
            "trajectory_id": "train_0",
            "time": [0, 2, 3],
            "observed": {"x": [10, 1, -2], "z": [5, 4, 3]},
            "predicted": {"x": [0, 1, -2], "z": [0, 4, 7]},
        },
        {
            "trajectory_id": "train_1",
            "time": [0, 2, 3],
            "observed": {"x": [0] * 3, "z": [0] * 3},
            "predicted": {"x": [0] * 3, "z": [0] * 3},
        },
    ]
    pair = {
        "target": "x",
        "start": 1,
        "peak_time": 3,
        "on": "train_0",
        "off": "train_1",
    }
    d = assess(records, pair)
    assert d["x"]["level_rmse"] == 0
    assert d["z"]["observed_at_focal_peak"] == 3
    assert d["z"]["predicted_at_focal_peak"] == 7
    assert d["z"]["level_rmse"] == 2
    for patch in ({"start": -1}, {"peak_time": 2}, {"off": "train_0"}):
        with pytest.raises(ValueError):
            assess(records, pair | patch)
    for patch in ({"trajectory_id": "test_1"}, {"time": [0, 1, 3]}, {"predicted": {}}):
        with pytest.raises(ValueError):
            assess([records[0], records[1] | patch], pair)
