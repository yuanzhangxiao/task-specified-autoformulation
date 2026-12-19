"""A robust interval only permits claims robust to unknown alternative labels."""

from scripts.graph_release import continuous_audit


def test_all_errors_and_decisions_are_counted():
    row = continuous_audit.evaluate("omitted", 32, 458, cells=6)
    assert row["false_exclusion"]["n"] == 0
    assert (
        row["decided_high_confidence_open"]["count"]
        <= row["decided_high_confidence_closed"]["count"]
    )
    assert (
        row["wrong_high_confidence_open"]["count"]
        <= row["wrong_high_confidence_closed"]["count"]
    )
    assert row["max_rss_gap"] <= 1
