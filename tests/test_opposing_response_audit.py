import numpy as np
import pytest

from scripts.check_opposition import audit, run
from scripts.opposing_response.field import HIGH, LOW, checked
from scripts.orion_feedback.data import Event


def test_recheck_rejected_endpoints(tmp_path):
    p = (LOW + HIGH) / 2
    t = np.linspace(0, 1, 31)
    v = Event(t, 0.2 * t, np.ones_like(t))
    y = checked(v, p)[0][:, -1]
    e = Event(t, v.u, np.r_[v.y[0], y])
    result = audit([e], p)
    assert result["mean"] < 1e-15
    assert result["events"][0]["independent"] < 1e-5
    with pytest.raises(ValueError, match="domain"):
        audit([e], p * 100)
    with pytest.raises(ValueError, match="Overlapping"):
        run(tmp_path, tmp_path, [])
