"""Never credit ineligible fits or confuse the screening rank with realized fit."""

import pytest

from scripts.readout_coverage.table import summarize


def test_training_ranks_with_asymmetric_failures_and_ties():
    forms = [
        {
            "key": k,
            "readout": {},
            "invitation": i + 1,
            "raw_rank": 4 - i,
            "within_link": 1,
            "restriction": "not_applicable" if k == "d" else "eligible",
        }
        for i, k in enumerate("abcd")
    ]
    scores = {}
    for k in "abcd":
        for arm in ("free", "fixed"):
            if k == "d" and arm == "fixed":
                continue
            for start in range(2):
                errors = {
                    "a": [0.4, 0.4],
                    "b": [0.1, 0.05],
                    "c": [0, 0],
                    "d": [0.05, 0.1],
                }[k]
                failed = k == "c" or (k == "b" and arm == "fixed" and start == 1)
                scores[k, start, arm] = {
                    "calls": 10,
                    "audit_integrations": 4,
                    "start": start,
                    "issues": ["bad"] if failed else [],
                    "recovery": "consistent",
                    "nmse": errors[start],
                    "parity": True if k == "a" else None,
                }
    screen = {"forms": forms, "regressions": 80}
    table = summarize(screen, {"a": ["slot", "slot2"]}, scores)
    a = table["free"]
    assert a["qualified_forms"] == 3 and a["qualified"] == 6
    assert a["best_returned"]["key"] == "b" and a["best_returned"]["best"]["start"] == 1
    assert a["best_nominee"]["rank"] == 3 and a["best_nominee"]["best"]["start"] == 0
    assert a["change_from_nominee"] == pytest.approx(-0.35)
    assert a["original_parity"] == 2 and a["calls"] == 80
    assert table["forms"]["c"]["free"]["rank"] is None
    assert table["fixed"]["failures"] == {"bad": 3}
    assert table["by_start"]["paired"] == 3 and table["by_form"]["higher"] == 1
    scores["a", 0, "free"]["start"] = 1
    with pytest.raises(ValueError, match="Missing"):
        summarize(screen, {}, scores)


def test_an_empty_screen_is_an_explicit_abstention():
    record = summarize({"forms": [], "regressions": 32}, {}, {})
    assert record["free"]["best_returned"] is None
    assert record["fixed"]["change_from_nominee"] is None
    assert record["by_start"]["median_fixed_minus_free"] is None
