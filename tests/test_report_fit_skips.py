"""Hold each reason to the corresponding promise during independent replay."""

import pytest

from scripts.report_fit_skips import compare


def test_release_dominated_but_never_an_infeasible_skip():
    a = {"tau": 2, "key": "xy", "prior": 0.3}
    b = dict(a, action="solve", result="eligible", nmse=0.4)
    scan = {"profiles": [dict(a, action="dominated")]}
    result = compare(scan, {"profiles": [b]})
    assert result["dominated", "eligible"] == 1
    with pytest.raises(ValueError, match="tie"):
        compare(scan, {"profiles": [dict(b, nmse=0.3)]})
    for action in ["order", "caps"]:
        with pytest.raises(ValueError, match="Feasible"):
            compare({"profiles": [dict(a, action=action)]}, {"profiles": [b]})
    with pytest.raises(ValueError, match="winner"):
        compare(scan, {"ordered": {}, "profiles": [b]})
