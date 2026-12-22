"""Run the actual equations stage on a synthetic, unregistered coupled graph."""

from copy import deepcopy

import pytest

from scripts.coupled_revision import effort
from scripts.protected_rehearsal import policy, search, shapes
from tests.test_coupled_revision_rank import _task


def test_locked_equations_recover_signal_and_skip_duplicates(tmp_path, monkeypatch):
    study = shapes.Study(**vars(_task()))
    grid = study.grid()
    base = search.origin(study, grid)
    job = search.Search(study, tmp_path, "frozen", grid)
    result = search.equations(job, base)
    chosen, logs, refs, info = result
    assert len(logs) == 14 and len(info["pool"]) >= 1
    assert any(v["status"] == "exhausted" for v in logs[:8])
    assert sum(v["calls"] for v in logs) <= 14 * 36
    assert policy.error(chosen["expanded"]) <= policy.error(chosen["simple"])
    assert policy.error(chosen["simple"]) < policy.error(base)
    assert refs[-1] == chosen["simple"]
    assert not shapes.lost(base["review"]["report"], refs[-1]["review"]["report"])

    def failure(*a):
        raise AssertionError("Repeated solve")

    monkeypatch.setattr(effort, "_attempt", failure)
    assert result == search.equations(job, base)
    with pytest.raises(ValueError):
        search.equations(search.Search(study, tmp_path, "another", grid), base)
    invalid = deepcopy(result[0]["simple"])
    with pytest.raises(ValueError):
        search.screen_slot({"slot": {"audits": []}, "admitted": [invalid]}, refs)
