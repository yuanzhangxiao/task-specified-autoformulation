"""A different integrator can move both sides of a comparison."""

import numpy as np
import pytest

from scripts.separate_review import precision as s


def test_norm_bound_and_identical_pair_cancellation():
    r = np.array([-1.0, 3.0])
    e = np.array([0.1, -0.2])
    bound = s.radius(float(np.mean(r**2)), float(np.sqrt(np.mean(e**2))))
    assert abs(np.mean((r + e) ** 2 - r**2)) <= bound
    assert s.radius(0, 2) == 4
    assert s.radius(4, 3) == 21
    with pytest.raises(ValueError):
        s.radius(np.nan, 1.0)
    with pytest.raises(ValueError):
        s.radius(1, -1e-8)
    a = (0.0, 4.0, "same")
    assert s.paired(a, a) == 0
    with pytest.raises(ValueError):
        s.paired(a, (1.0, 4.0, "same"))


def test_roundoff_may_affect_relative_margin_and_sign():
    # A shared contribution cancels in the difference but could still
    # shift the scale defining a material gain.
    same = (2.0, 1.0, "c")
    hit = s.summarize("x", "v", [(same, same), ((2.21, 0, "a"), (2, 0, "b"))])
    assert hit["sign_stable"] and hit["material"] and not hit["material_stable"]
    miss = s.summarize("x", "v", [((2.0001, 0.001, "a"), (2, 0.001, "b"))])
    assert not miss["sign_stable"] and miss["material_stable"]
    strong = s.summarize("x", "v", [((4, 0.001, "a"), (2, 0.001, "b"))])
    assert strong["sign_stable"] and strong["material_stable"]
