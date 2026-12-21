"""Test treatment isolation and call accounting with offline receipts."""

import pytest

from scripts.equal_expansion import panel
from scripts.open_expansion import experiment, novelty, simulator
from tests.test_open_expansion_study import _control, _provide
from tests.test_prompt_20b_transport import run


def test_novelty_subset(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "N", 3)
    monkeypatch.setattr(simulator, "N_BLOCKS", 1)
    monkeypatch.setattr(experiment, "snapshot", _control)
    experiment.freeze(tmp_path / "prompts")
    saved = novelty.freeze(tmp_path)
    assert list(saved["items"]) == ["rep-2-batch-0"]
    assert novelty.read(tmp_path, replies=False)[0] == saved
    with pytest.raises(ValueError, match="Incomplete"):
        novelty.read(tmp_path)
    run(tmp_path / "novelty" / "rep-2-batch-0" / "20b", _provide)
    rows = novelty.read(tmp_path)[1]
    assert sorted(r["extra"]["seed"] for r in rows.values()) == [108, 109, 110]
    assert all(r["extra"]["status"] == "valid" for r in rows.values())
    assert not any(
        k in novelty.EXTRA.lower()
        for k in ["arctan", "asinh", "fractional", "telescope", "cstr"]
    )
    monkeypatch.setattr(novelty, "EXTRA", "different instruction")
    with pytest.raises(ValueError, match="difference"):
        novelty.read(tmp_path, replies=False)
