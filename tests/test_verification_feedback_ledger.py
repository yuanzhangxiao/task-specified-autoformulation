"""Every attempted start is charged. Every enrollment has equal planned effort."""

import pytest

from scripts.verification_feedback import ledger
from tests.test_verification_feedback_choices import row
from tests.test_verification_feedback_diagnosis import fit


def test_tally_detects_missing_slots_and_work():
    base = {"system": "opaque", "panel": "study", "parent": "g", "action": "construct"}
    calls = [
        base | {"method": arm, "whole": 20, "window": 10, "calls": 30}
        for arm in ledger.ARMS
        for _ in range(20)
    ]
    tables = {"interventions": [base], "attempts": calls}
    assert ledger.tally(tables)["attempts"] == 20 * len(ledger.ARMS)
    calls[0]["calls"] = 20
    with pytest.raises(ValueError, match="charge"):
        ledger.tally(tables)
    calls.pop(0)
    with pytest.raises(ValueError, match="Unbalanced"):
        ledger.tally(tables)


def test_wrongly_losing_a_prior_consistent_claim_cannot_pass_forecast_accounting():
    p = {
        "panel": "study",
        "selection": "k",
        "covered": False,
        "rows": {"k": row(0.5, "consistent")},
    }
    child = fit(0.1, "unresolved")
    child["option"]["model"] = {"instance": "example"}
    summary = {
        "decisions": {
            "study/keep": {
                "complete": {"primary": {"key": "new-01-0"}},
                "declared": {"scientific": None},
            }
        }
    }
    with pytest.raises(ValueError, match="Forecast lost"):
        ledger.prospect(p, summary, {"new-01-0": child}, "keep", {})
