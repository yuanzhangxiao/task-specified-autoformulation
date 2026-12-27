"""Extra meshes are evidence, independent of the original label."""

import pytest

from scripts.mechanism_effects import resolution
from tests.test_mechanism_effects_variations import linear


def test_both_extra_grids_are_reported():
    s = linear([1], [-1], [0], [[0]])
    raw = {"steps": 4, "training": 0.5}
    tests = resolution.check(s, None, raw)
    assert raw["steps"] == 4
    assert [v["steps"] for v in tests] == [8, 16]
    assert tests[0]["mesh"] > tests[1]["mesh"]
    assert tests[1]["pairs"][0]["results"]["via"] == "negative"
    with pytest.raises(ValueError):
        resolution.check(s, None, {"steps": 0, "training": 0})
