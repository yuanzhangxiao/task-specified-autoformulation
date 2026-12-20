"""Closed graph selection, non-use of hidden outcomes and restart checks."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import dynamics, search, structure, study
from tests.test_closed_response_structure import TASK, solution


def trial(model, loss, n_bad=0, missed=0):
    return {
        "model": model,
        "audit": {"eligible": True},
        "metrics": {
            "domains": [],
            "nmse": loss,
            "losses": [0.5 * loss, 1.5 * loss],
            "resolved": 10 - n_bad,
            "pairs": 10,
            "misses": {"p": missed},
            "secondary": [{"resolved": False}] * n_bad,
        },
    }


def test_selection_uses_only_eligible_fitting_metrics():
    _, m = solution()
    entries = {
        "routed-1-2": trial(m, 0.12),
        "direct-1-0": trial(m, 0.1, missed=1),
        "routed-1-1": trial(m, 0.1, n_bad=1),
        "direct-2-1": trial(m, 0.29),
    }
    assert search.select(entries) == "routed-1-2"
    assert search.select(entries, "loss_only") == "direct-1-0"
    entries["routed-1-2"]["audit"]["eligible"] = False
    assert search.select(entries) == "direct-1-0"
    entries["routed-1-1"]["metrics"]["domains"] = ["p"]
    assert search.decision(entries)["routed"] is None
    assert search.select({"bad": {"failure": "failed"}}) is None


def test_repeats_unchanged_and_reports_unidentified_input(tmp_path, monkeypatch):
    rows, _ = solution(False)
    # Short optimizer budget only in this smoke test. Same identity and binding.
    monkeypatch.setattr(search, "ROUNDS", ((2, 0.0, 0.0),))
    monkeypatch.setattr(search, "FAMILIES", {"direct": {"interact": False}})
    subset = tmp_path / "subset"
    d = search.fit(subset, TASK, rows)
    assert d["contract"]["unvaried"] == ["w"] and 8 <= len(d["trials"]) <= 10
    assert search.fit(subset, TASK, rows) == d
    assert all("model" in trial for trial in d["trials"].values())
    x = inputs(rows[0])
    x["inputs"]["w"][-1] += 1.0
    report = study.forecast(d, {"new": x})
    assert report["protected"]["new"]["unsupported_changes"] == ["w"]
    bad = deepcopy(x)
    bad["targets"] = rows[0]["targets"]
    with pytest.raises(ValueError):
        dynamics.simulate(next(iter(d["trials"].values()))["model"], [bad])
    rows[0]["targets"]["p"][-1] += 1.0
    with pytest.raises(ValueError, match="frozen artifact"):
        search.fit(subset, TASK, rows)


def test_unknown_input_role_is_a_reason_to_skip(tmp_path):
    rows, _ = solution()
    rows[0]["inputs"]["f"][0] = 5.0
    assert structure.contracts(TASK, rows)["status"] == "unsupported_structure"
    d = search.fit(tmp_path / "none", TASK, rows)
    assert d["choices"] == {} and not study.forecast(d, {})
