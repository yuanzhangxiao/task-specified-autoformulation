"""Coverage must hold for whole panels and account for open intervals."""

import pytest

from scripts.flow_verifier import calibration as c
from scripts.flow_verifier import features


def test_tied_peaks_and_undefined_return():
    t, x = c.signals()
    a = features.bounds(t, x[1], 0)
    b = features.bounds(t, -x[1], 0)
    assert a.times == (6.0, 18.0) and not c.misses(a, b)
    close = x[1].copy()
    close[6] = -0.79
    assert c.misses(a, features.bounds(t, close, 0)) == {"time"}
    assert c.misses(a, features.bounds(t, x[1], 2)) == {"open"}


def test_resume_and_recompute_are_identical(tmp_path):
    assert c.draw(4, 4) == c.draw(4, 4)
    with pytest.raises(ValueError):
        c.draw(True)
    out = c.run(tmp_path, blocks=1)
    assert c.run(tmp_path, blocks=1) == out
    assert c.run(tmp_path, blocks=1, verify=True) == out
    s = out["results"]["simultaneous"]
    assert s["n"] == 100
    assert s["features_outside"] <= s["levels_outside"]
    assert s["level_coverage_exact"] >= 0.95
    with pytest.raises(ValueError):
        c.run(tmp_path, blocks=2)
