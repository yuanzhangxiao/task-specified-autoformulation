"""The allocation diagnostic cannot claim agreement from a partial solve."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import check_contiguous_fits as diagnostic
from scripts import parent_breadth_checks as gates
from tests.test_run_parent_breadth import _packet


def test_reproduce_receipt_and_refuse_unverified_match(tmp_path):
    packet = _packet()
    spec = packet["pool"][0]["variants"][0]["spec"]
    expected = gates.deep(tmp_path, packet, spec, 400, "prior")
    baseline = sealed_read(tmp_path / "fits/model.json")["result"]
    fresh = diagnostic.solve(packet, spec, 400)
    row = diagnostic.compare(fresh, baseline, expected)
    assert row["match"] and sum(row["calls"]) == expected["calls"]
    short = diagnostic.solve(packet, spec, 12)
    assert not diagnostic.compare(short, baseline, expected)["match"]
    changed = deepcopy(fresh)
    changed["attempts"][0]["parameters"]["a"] += 0.1
    assert not diagnostic.compare(changed, baseline, expected)["match"]
    with pytest.raises(ValueError, match="authenticated"):
        diagnostic.compare(fresh, baseline | {"nmse": -1}, expected)
    with pytest.raises(ValueError, match="remaining"):
        diagnostic.compare(fresh | {"unspent": [0, 0]}, baseline, expected)
    with pytest.raises(ValueError, match="screened"):
        diagnostic.solve(packet | {"blockers": {"x": True}}, spec, 400)
    with pytest.raises(ValueError, match="separate"):
        diagnostic.run(tmp_path, tmp_path / "stress", tmp_path / "extra")
