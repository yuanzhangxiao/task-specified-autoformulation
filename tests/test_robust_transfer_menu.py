"""Equal opportunities and no selecting a failed or another method's model."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.robust_transfer import menu, solver
from tests.test_protected_functions_routes import matched_problem


def test_on_clean_matched_data_strong_missing_input_improves_and_resume_is_exact(
    tmp_path,
):
    p, _, parent = matched_problem()
    ledger = solver.Search(p, tmp_path, "menu", False)
    out = menu.calculate(ledger, parent, [])
    assert out["proposal"]["link"]["source"] == "u2"
    assert out["arms"]["direct"]["loss"] < 1e-7
    assert out["arms"]["polish"]["loss"] >= out["before"]["bound"] - 1e-8
    assert out["arms"]["compact"]["floor"] == {"y1": 0}
    assert all(
        len(r["attempts"]) == 3 and r["calls"] <= 324 for r in out["arms"].values()
    )
    assert out["arms"]["direct"]["attempts"][0] == out["arms"]["compact"]["attempts"][0]
    assert 6 <= out["physical"]["starts"] <= 8
    assert (
        menu.choice(out, parent, "compact")["result"]["loss"]
        == out["arms"]["compact"]["loss"]
    )
    assert out == menu.calculate(replace(ledger, verify=True), parent, [])
    alone = menu.calculate(
        replace(ledger, root=tmp_path / "single"), parent, [], compact_only=True
    )
    assert len(alone["slots"]) == 3
    assert alone["arms"] == {"compact": out["arms"]["compact"]}
    assert menu.choice(alone, parent, "compact") == menu.choice(out, parent, "compact")
    changed = deepcopy(out)
    changed["arms"]["compact"]["slot"] = "base-0"
    with pytest.raises(ValueError, match="Unallocated"):
        menu.choice(changed, parent, "compact")
    changed = deepcopy(out)
    changed["slots"][out["arms"]["direct"]["slot"]]["admissible"] = False
    with pytest.raises(ValueError, match="Unqualified"):
        menu.choice(changed, parent, "direct")


def test_nongraph_honest_inheritance_and_refuse_unregistered_mode(tmp_path):
    p, _, parent = matched_problem()
    ledger = solver.Search(p, tmp_path, "skipped", False)
    for row in (None, {"readout": {}}):
        out = menu.calculate(ledger, row, [])
        assert not out["slots"]
        assert menu.choice(out, row, "polish") == row
        with pytest.raises(ValueError):
            menu.choice(out, row, "future")
    assert menu.commitments(None, {"selected": None}) == []
    assert menu.commitments(
        {"original": parent, "slots": [], "incumbent": "original"}, {"selected": parent}
    ) == [parent]
