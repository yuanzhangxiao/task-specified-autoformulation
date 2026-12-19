"""Training-only gain projection and domain checks."""

import numpy as np
import pytest

from scripts import profile_recovery as profile
from scripts.protected_response import _engine
from tests.test_candidate_fitting import _case


def test_domain_projection_and_failure():
    for start in (np.zeros(2), np.ones(2)):
        z, info = profile._project(
            np.eye(2), np.array([-2.0, 3.0]), np.eye(2), np.zeros(2), start
        )
        assert z == pytest.approx([0.0, 3.0])
        assert info["cuts"] == 1
    with pytest.raises(ArithmeticError):
        profile._project(
            np.eye(1),
            np.array([0.0]),
            np.array([[1.0], [-1.0]]),
            np.ones(2),
            np.zeros(1),
        )


def test_joint_gain_profile_and_distinct_starts():
    c, s, train = _case()
    e = _engine(c, s, train, 100, 2)
    a = profile.Profile(e)
    x, y = [a.solve(s["formula"]["parameters"], second=i) for i in range(2)]
    assert x["start"] != y["start"]
    assert x["parameters"] == pytest.approx(y["parameters"])
    assert x["nmse"] < 1e-10
    assert x["rollouts"] == 2 + len(a.names)
    e.free[:] = False
    with pytest.raises(ValueError, match="affine"):
        profile.Profile(e)
