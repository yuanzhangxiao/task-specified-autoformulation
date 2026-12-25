"""A sealed forecast for every row is mandatory before independent responses."""

import pytest

from scripts.probabilistic_assessment import study
from tests.test_constructed_study import mock


def test_two_stages_and_replay(tmp_path):
    folder, root = tmp_path / "data", tmp_path / "batch"
    panel = mock(folder)
    args = folder, root, panel.manifest
    with pytest.raises(ValueError, match="bank"):
        study.run("assess", *args)
    first = study.run("issue", *args)
    assert first == study.run("issue", *args)
    assert first["count"] == 2
    bank = first["bank"]
    assert not (folder / "b.json").exists()
    (folder / "hidden-b.json").rename(folder / "b.json")
    b = study.ids.sha(folder / "b.json")
    with pytest.raises(ValueError, match="Changed release"):
        study.run("assess", *args, bank="", outcomes=b)
    r = study.run("assess", *args, bank=bank, outcomes=b)
    assert r == study.run("assess", *args, bank=bank, outcomes=b)
    original = study.decisions(root, r["results"])
    assert len(original) == 2
    assert all(len(z["statements"]) == 5 for z in original.values())
    with pytest.raises(ValueError):
        study.decisions(root, bank)
    one = next((root / "decisions").glob("*.json"))
    one.write_bytes(one.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed release"):
        study.decisions(root, r["results"])
    with pytest.raises(ValueError, match="commitment"):
        study.run("assess", *args, bank=bank, outcomes=b)
