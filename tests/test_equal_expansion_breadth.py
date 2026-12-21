"""A wide common search precedes the two matched blocks. No simulator at selection."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from scripts.equal_expansion import breadth, menus, panel
from tests.test_equal_expansion_menus import CLUE, SUGGESTED, schema
from tests.test_equal_expansion_selection import prepared


def test_same_reserve_for_every_source_and_paid_deterministic_prefix():
    slots = schema("pressure", "moisture")
    wide = menus.distinct(
        menus.candidates(slots, menus.search.families("wide", 0), "wide"), []
    )
    shared = 30
    pool = menus.reserve(slots, wide, 6 * 62)
    choices = breadth.blocks(slots, CLUE, SUGGESTED, wide, pool, shared)
    without = breadth.blocks(slots, CLUE, [], wide, pool, shared)
    for arm, added in choices.items():
        expected = 62 if arm == "priced" else 32
        items = pool[: shared * 6] + added
        assert len(items) == expected * 6
        assert menus.charge(len(wide), expected) == (
            503127 if arm == "priced" else 268617
        )
        probes = np.stack([m.vector for m in wide + items])
        assert np.max(np.abs(np.tril(probes @ probes.T, -1))) < 1 - 1e-11
        if arm not in ("20b", "combined"):
            assert [e.record() for e in added] == [e.record() for e in without[arm]]
    assert [e.record() for e in without["20b"]] == [
        e.record() for e in without["reserve"]
    ]
    assert [e.record() for e in choices["combined"][:6]] == [
        e.record() for e in choices["20b"][:6]
    ]
    with pytest.raises(ValueError, match="Incomplete"):
        breadth.blocks(slots, CLUE, SUGGESTED, wide, pool[:-1], shared)
    with pytest.raises(ValueError):
        breadth.blocks(slots, CLUE, ["evil(X)"], wide, pool, shared)


def configure(root, monkeypatch):
    monkeypatch.setattr(panel, "TRAIN", 71)
    monkeypatch.setattr(panel, "draw", lambda: (panel.Law("direction", 1, "sin"),))
    monkeypatch.setattr(breadth, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(breadth, "SHARED", 2)
    prepared(root, monkeypatch)


def test_selection_and_resume_without_simulator(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        breadth.load(tmp_path)
    monkeypatch.setattr(
        panel, "simulate", lambda *a: pytest.fail("simulation at selection")
    )
    monkeypatch.setattr(panel, "draw", lambda: pytest.fail("hidden laws at selection"))
    index = breadth.train(tmp_path)
    assert index == breadth.train(tmp_path)
    saved, _, records = breadth.load(tmp_path)
    assert index == saved
    row = records["case-000"]
    assert len(row["draws"]) == 3 and len(row["losses"]) == 2
    for draw in row["draws"].values():
        assert set(draw) == {"20b", "combined"}
        assert all(t["subsets"] == menus.charge(48, 4) for t in draw.values())
    path = tmp_path / "breadth/case-000/choice.json"
    path.write_text(path.read_text().replace('"index"', '"idx"'))
    with pytest.raises(ValueError, match="digest"):
        breadth.load(tmp_path)
