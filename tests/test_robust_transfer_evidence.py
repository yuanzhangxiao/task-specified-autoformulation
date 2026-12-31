"""Budget checks and role accounting on synthetic receipts."""

from copy import deepcopy

import pytest

from scripts.robust_transfer import backup, evidence, solver, study
from tests.test_protected_functions_routes import matched_problem


def test_all_arms_charged_only_for_their_own_work(tmp_path):
    problem, _, parent = matched_problem()
    report, choices = study.compare(
        solver.Search(problem, tmp_path, "a", False), {"trials": {}}, parent, []
    )
    ledger = report["panel"]
    evidence._validate(ledger, parent)
    original = {"starts": 9, "calls": 100, "formal": False}
    rows = {
        k: evidence._cell(original, parent, report, k, choices[k], k)
        for k in backup.ARMS
    }
    for k in ("direct", "polish", "compact", "combined"):
        assert rows[k]["total_starts"] == 12
        assert 100 <= rows[k]["total_calls"] <= 424
        assert rows[k]["added_audits"] <= 6
    assert rows["compact"]["screens"] >= rows["direct"]["screens"] >= 1
    assert rows["polish"]["screens"] == 0 and rows["backup"]["linear_solves"] == 0
    assert (
        rows["shield"]["total_calls"] == 100 and rows["combined"]["linear_solves"] > 0
    )
    assert rows["combined"]["primary"] == rows["compact"]["primary"]
    assert rows["direct"]["link"]
    assert rows["combined"]["formal"] == choices["combined"]["supported"]
    corrupt = deepcopy(ledger)
    corrupt["physical"]["starts"] += 1
    with pytest.raises(ValueError, match="charges"):
        evidence._validate(corrupt, parent)
    corrupt = deepcopy(ledger)
    corrupt["arms"]["compact"]["attempts"][0] = "unknown"
    with pytest.raises(ValueError, match="shared"):
        evidence._validate(corrupt, parent)
    corrupt = deepcopy(ledger)
    corrupt["arms"]["direct"]["calls"] += 1
    with pytest.raises(ValueError, match="attempt"):
        evidence._validate(corrupt, parent)
