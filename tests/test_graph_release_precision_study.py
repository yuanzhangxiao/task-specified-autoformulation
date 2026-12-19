"""The sensitivity comparison must be deterministic and independently checked."""

import pytest

from scripts.graph_release.precision_study import run


def test_units_replay(tmp_path):
    result = run(tmp_path, 3)
    assert run(tmp_path, 3) == result
    s = result["cases"]
    assert s["affine"]["flagged"] == 9
    assert s["exact_copy"]["flagged"] == 12
    assert s["independent"]["flagged"] == s["resolved"]["flagged"] == 0
    assert s["resolved"]["max_error"] < 1e-12
    assert all(r["max_shifted_error"] < 1e-12 for r in s.values())
    with pytest.raises(ValueError):
        run(tmp_path, 4)
