"""Verify the common fit before using any 20B proposal or new schedules."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.equal_expansion import panel, select, study
from tests.test_equal_expansion_study import provider
from tests.test_prompt_20b_transport import run


def prepared(root, monkeypatch):
    monkeypatch.setattr(panel, "N", 1)
    monkeypatch.setattr(select, "ProcessPoolExecutor", ThreadPoolExecutor)
    study.freeze(root / "prompts")
    for slug, _ in study.batches():
        run(root / "prompts" / slug / "20b", provider)


def test_replay_without_access_to_laws_or_schedules(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("Unexpected simulator access")

    monkeypatch.setattr(panel, "simulate", fail)
    monkeypatch.setattr(panel, "draw", fail)
    with pytest.raises(FileNotFoundError):
        select.select(tmp_path, True, 4)
    for paired in (False, True):
        index = select.select(tmp_path, paired, 4)
        assert index == select.select(tmp_path, paired, 4)
    saved, items = select.load(tmp_path, True, 4)
    assert saved == index
    assert set(items["case-000"]) == {"0", "1", "2"}
    assert not (tmp_path / "assess").exists()
    with pytest.raises(ValueError):
        select.load(tmp_path, True, 2)
    f = tmp_path / "baseline/case-000/fixed.json"
    value = json.loads(f.read_text())
    value["value"]["selection"]["2"] = 3
    f.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="digest"):
        select.load(tmp_path, True, 4)
