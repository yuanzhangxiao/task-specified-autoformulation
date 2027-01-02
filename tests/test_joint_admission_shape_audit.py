import numpy as np
import pytest

from scripts.joint_admission import shape_audit as checks


def test_competitor_floor_with_near_tie_and_wrong_winning_sign():
    a = np.zeros(101)
    a[[8, 78]] = [1.01, -1.0]
    report = checks.competitor(a, 0.0)
    assert report["swap_floor"] == pytest.approx(5e-7)
    b = a.copy()
    b[[8, 78]] = [1.005, -1.0050001]
    v = checks.comparison_row(a, b, list(range(len(a))), 0.0, 1.0)
    assert v["flip"] and not v["clear_flip"] and v["near"]
    assert v["direction_at_peak"] and not v["winning_sign"]
    assert v["absolute_steps"] == 70 and v["relative_time"] == pytest.approx(0.7)
    assert 5e-7 < v["nmse"] < 5.001e-7
    flat = checks.comparison_row(a, np.zeros(101), list(range(101)), 1e-7, 1.0)
    assert flat["absolute_steps"] is None and flat["winning_sign"] is None
    assert flat["label"] == "absent"


def test_zero_departure_mixed_service_and_malformations():
    frames = [{"targets": {"v": [3, 4, 5]}}]
    truth = {"v": [[3.0, 4.0, 5.0], [3.0, 5.0, 6.0], [3.0, 5.0, 6.0], [3.0, 6.0, 7.0]]}
    responses = {
        str(i): {
            "forecast": {
                "curve": {
                    "fallback": i == 0,
                    "time": [0.0, 1.0, 2.0],
                    "targets": {"v": v},
                },
                "served": "alternative" if i == 0 else "primary",
            }
        }
        for i, v in enumerate(truth["v"])
    }
    metrics, table = checks.measurements(frames, truth, responses)
    assert metrics["nmse"] == 0 and len(table) == 8
    assert all(v["nmse"] == 0 and v["winning_sign"] for v in table)
    assert sum(not e["one_service"] for e in table) == 2
    with pytest.raises(ValueError):
        checks.competitor(np.array([1.0, 2.0, 3.0]), 0.0)
    with pytest.raises(ValueError):
        checks.comparison_row(
            [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 1.0], 0.0, 1.0
        )
