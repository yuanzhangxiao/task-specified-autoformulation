"""Only replay registered finalists and never select a replacement after fitting."""

from copy import deepcopy

import pytest

from scripts import stress_adaptive_allocations as study
from tests.test_run_parent_breadth import _packet


def test_replays_both_budgets_and_rejects_control_change(tmp_path, monkeypatch):
    p = _packet(2)
    arms = {
        k: study.panel.search._arm(tmp_path / "archive", "x", p, int(k), 8000, False)[0]
        for k in ("2", *study.WIDTHS)
    }
    out = tmp_path / "diagnostic"
    result = study.compare(out, p, arms, "paired")
    assert result["parent"] == arms["2"]["winner"]
    assert result["fits"].keys() == set(study.WIDTHS)
    monkeypatch.setattr(
        study.panel.search.engine.candidate_fitting,
        "fit_candidate",
        lambda *a, **kw: pytest.fail("repeated search"),
    )
    assert study.compare(out, p, arms, "paired") == result
    bad = deepcopy(arms)
    bad["12"]["stages"][-1]["records"][result["parent"]]["calls"] += 1
    with pytest.raises(ValueError, match="control"):
        study.compare(out, p, bad, "paired")
    with pytest.raises(ValueError, match="Separate"):
        study.run(tmp_path, out)
    assert study.compare(out, {}, {"2": {"winner": None}}, "x") == {"parent": None}
