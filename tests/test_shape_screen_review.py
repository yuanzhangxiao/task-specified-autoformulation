"""Regress the score table, HTML escaping and decisions with ties."""

from scripts.shape_screen import review


def test_schedule_threshold_and_means():
    rows = [
        {"schedules": [1.0, 0.9, 1.0, 1.1]},
        {"schedules": [1.0, 1.0 + 1e-12, 0.9, 0.9]},
        {"schedules": []},
    ]
    result = list(review.timing_rows(rows))
    assert result[0][2:] == (0, 2, 0)
    assert result[1][2:] == (1, 1, 0) and float(result[1][1]) == 0.95
    assert result[3][2:] == (1, 0, 1)


def test_safe_export_fields():
    table = review.table(["<label>"], [("<script>",)])
    assert "<script>" not in table and "&lt;label&gt;" in table
    assert review.literal("@x") == "'@x"
    assert review.literal("  =A1") == "'  =A1"
    assert review.literal(-1) == -1
