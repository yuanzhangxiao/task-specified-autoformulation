"""Filter by the public roles and response, require a verified complete fit."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.phase_c_run import widen


def test_rank_preserves_incumbent():
    assert widen.rank({}) is None

    def entry(v):
        return {"result": {"mean": v}}

    items = {
        "p": entry(0.21),
        "q": entry(0.1),
        "r": entry(0.1 - 1e-14),
        "f": {"result": {"failure": "numerical"}},
    }
    assert widen.rank(items) == "q"


def test_eligibility_and_rebinding(tmp_path, monkeypatch):
    rows = [{"time": [0, 1]}, {"time": [0, 1]}]
    edit = {
        "public": content_hash(["P", rows]),
        "artifact_sha256": "decision",
        "name": "other",
        "review": {"accept": True},
    }
    out = widen.review(tmp_path / "one", tmp_path / "start", (edit,), "P", rows)
    assert not out["selected"] and out["reason"] == "other_selected_structure"
    with pytest.raises(ValueError):
        widen.review(tmp_path / "one", tmp_path / "start", (edit,), "Q", rows)
    edit = dict(edit, name="cycle")
    monkeypatch.setattr(widen.cold, "scope", lambda *_: ({"mode": "whole"}, {}))
    assert widen.scope(edit, "P", rows) == "eligible"
    changed = deepcopy(rows)
    changed[-1]["time"][1] = 0.5
    assert widen.scope(edit, "P", changed) == "unaligned_grid"
    monkeypatch.setattr(widen.cold, "scope", lambda *_: ({"excluded": True}, {}))
    assert "requires" in widen.scope(edit, "P", rows)
