"""Driver-only additions never require a future observation."""

import numpy as np
import pytest

from scripts.shape_response import profile
from scripts.shape_response.waves import Exposure


def rising():
    t = np.linspace(0, 5, 41)
    v = np.sin(t * np.pi / 5) ** 2
    fits = Exposure(t / 5, v[None, :]).wave(9, 2)
    rows = [
        {
            "time": t.tolist(),
            "inputs": {"external": v.tolist()},
            "targets": {"level": (3 + 2 * fits[0]).tolist()},
        }
    ]
    matrix = {"A": [[-0.3]], "states": ["level"], "targets": ["level"]}
    driver = {"driver": "external", "area": 5, "sign": 1, "zero": 0}
    return rows, matrix, driver


def test_variable_projection_recovers_a_synthetic_input_without_changing_starts():
    rows, matrix, driver = rising()
    p = profile.Problem(
        matrix, rows, [{"level": [3.0] * 41}], driver, {"level": 1.0}, ridge=1.0e-10
    )
    out = p.fit(profile.Family(1), np.array([[7.0, 3.0, 0.0]]))
    assert out["terms"][0] == pytest.approx([9.0, 2.0, 0.0], rel=1.0e-5)
    assert out["coefficients"] == pytest.approx([2.0])
    assert p.predict(out)[0]["level"] == pytest.approx(rows[0]["targets"]["level"])
    with pytest.raises(ValueError):
        p.fit(profile.Family(2), np.ones((1, 3)))
    with pytest.raises(ValueError):
        profile.Family(0)


def test_entire_training_grids_must_align_for_projection():
    rows, _, driver = rising()
    rows[0]["time"][10] += 0.03
    with pytest.raises(ValueError):
        profile.normalize(rows, driver)
