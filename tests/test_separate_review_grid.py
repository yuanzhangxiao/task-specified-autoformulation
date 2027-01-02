from copy import deepcopy

import pytest

from scripts.separate_review import grid
from tests.test_separate_protection_admission import known


def test_error_direction_includes_unresolved_and_tie():
    old = {"8": 0.1, "16": 0.1, "32": 0.1}
    new = {"8": 0.10001, "16": 0.100001, "32": 0.099}
    a = grid.compare(new, old)
    assert a["reversal"] and a["as_large"]
    b = grid.compare(old, old)
    assert not b["reversal"] and not b["as_large"]
    c = grid.compare(new | {"16": None}, old)
    assert not c["complete"] and c["as_large"] is None
    report = grid.report([a, b, c])
    assert report["unavailable"] == 1 and report["sign_changes"] == 1
    assert grid.direction(1e-14, 0) == "tie"


def test_level_check_maps_to_the_old_sites_and_is_immutable(tmp_path):
    task, service, _ = known()
    q = service["selected"]
    baseline = deepcopy(q)
    x = grid.cached(task.data, q, tmp_path, "method", False)
    assert x == grid.cached(task.data, q, tmp_path, "method", True)
    assert x["8"] == pytest.approx(q["result"]["loss"])
    assert x["32"] == pytest.approx(x["16"], abs=1e-6)
    assert q == baseline
    with pytest.raises(ValueError):
        grid.cached(task.data, q, tmp_path, "changed", True)
