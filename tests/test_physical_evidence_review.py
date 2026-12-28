"""Check agreement between the published sensitivity results and the claim."""

import csv
import io

import pytest

from scripts.physical_evidence import review


def _case(state, existing, added):
    return {
        "target": state,
        "old_rival": existing,
        "rivals": {"one": {"status": "evaluated", "rms": added}},
    }


def test_common_tolerance_needs_each_resolution_and_each_rival():
    first = _case(0.08, 0.2, 0.15)
    next_one = _case(0.05, 0.1, 0.3)
    lo, hi = review.threshold_range({"one": first, "two": next_one})
    assert (lo, hi) == (0.08, 0.1)
    for tau in (lo, 0.09, hi):
        assert (lo < tau < hi) == (tau == 0.09)
    # Each sample design has a valid interval, but the intersection can be empty.
    first["target"] = 0.11
    assert review.threshold_range({"x": first, "y": next_one}) == (0.11, 0.1)


def test_incomplete_comparison_is_never_silently_dropped():
    item = _case(0.0, 0.21, 0.11)
    item["rivals"]["one"] = {"status": "saturated"}
    with pytest.raises(ValueError, match="unavailable"):
        review.threshold_range({"one": item})
    with pytest.raises(ValueError, match="Invalid"):
        review.threshold_range({"one": _case(0.03, 0.1, float("nan"))})
    with pytest.raises(ValueError, match="No comparisons"):
        review.threshold_range({})


def test_competing_rivals_export_one_row_per_experiment():
    case = {"sensor": " +a", "system": "@b"}
    record = {
        "positions": 12,
        "fractions": [0.5],
        "rms": {"proposed": 0.02, "z": 0.4, "quadratic": 0.01, "history": 0.5},
        "status": "another_explanation_fits",
        "integer": {"first_possible": None, "first_sufficient": None},
    }
    grid = {
        "position_count": 240,
        "target": 0.04,
        "old_rival": 0.35,
        "rivals": {"quadratic": {"rms": 0.12}, "history": {"rms": 0.18}},
        "status": "within_and_separated",
    }
    row = {
        "sensor": case["sensor"],
        "timing": dict.fromkeys(review.SCHEDULES, record),
        "checks": {"grid": grid},
    }
    items = list(
        csv.DictReader(io.StringIO(review.review_table({"cases": [case]}, [row])))
    )
    assert [x["comparison"] for x in items] == [*review.SCHEDULES, "grid"]
    assert all(x["system"] == "'@b" and x["sensor"] == "' +a" for x in items)
    assert items[0]["status"] == "Shared" and items[-1]["status"] == "Distinct"
    assert items[0]["closest_original_rmse"] == "0.4"
    assert items[0]["primary_min_upper_if_evaluated"] == ""


def test_table_treats_untrusted_names_as_text():
    name = "<img src=x>"
    table = review._table(name, [name], [[name]])
    assert table.count("&lt;img src=x&gt;") == 3 and name not in table


def test_release_rejects_an_unpinned_sensitivity_result(monkeypatch, tmp_path):
    monkeypatch.setattr(review.rivals, "run", lambda *_: "f" * 64)
    with pytest.raises(ValueError, match="Unverified release for rivals"):
        review.replay(tmp_path, tmp_path, True)
