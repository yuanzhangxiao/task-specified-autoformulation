import numpy as np
import pytest

from scripts.probability_challenge import calibration


def test_replicated_draws(tmp_path):
    a = calibration.run(tmp_path, chunks=1)
    assert a == calibration.run(tmp_path, chunks=1)
    assert a["n"] == calibration.COUNT
    assert np.isfinite(list(a["standardized_error"].values())).all()
    with pytest.raises(ValueError):
        calibration.run(tmp_path, chunks=2)


def test_known_conditional_variance():
    s = calibration.assess(np.array([1, 1, 1, 0]), np.full(4, 0.5))
    assert s["standardized_error"] == 1.0
    with pytest.raises(ValueError, match="Degenerate"):
        calibration.assess(np.array([1]), np.array([1.0]))
