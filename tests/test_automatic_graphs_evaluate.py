"""The choice to fill a missing graph cannot depend on the truths."""

import pytest

from scripts.automatic_graphs import evaluate


def test_keep_incumbents_and_failures():
    row = {"targets": {"result": [0.0, 1.0, 2.0]}}
    good = {"status": "forecast", "warnings": [], "predicted": row["targets"]}
    bad = {
        "status": "forecast",
        "warnings": [],
        "predicted": {"result": [0.0, -2.0, -1.0]},
    }

    def check(method, alternative):
        old = {"method": method, "attempts": {method: good}}
        return evaluate.compare(row, {"result": 1.0}, old, {"selected": alternative})

    assert not check("saved_fit", bad)["changed"]
    new = check("response_reference", bad)
    assert new["changed"] and new["scores"]["combined"]["nmse"] == 9.0
    fail = check("persistence", {"status": "failed", "reason": "diverged"})
    assert not fail["changed"]
    summary = evaluate.aggregate([new, fail])
    assert summary["selected"]["total"] == 2 and summary["selected"]["valid"] == 1
    assert summary["combined"]["mean"] == 4.5
    with pytest.raises(ValueError, match="Reserved"):
        evaluate.compare(row, {"result": 1.0}, {"method": "x"}, {"prior": bad})
