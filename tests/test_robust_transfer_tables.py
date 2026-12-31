"""Check deterministic exports and weighted independent counts."""

import csv
import io
import zipfile

import pytest

from scripts.robust_transfer import tables


def test_safe_text_stable_archive_closed_member_names(tmp_path, monkeypatch):
    records = [{"field": "=A1", "score": -0.125}, {"field": "  @SUM(0)", "score": 0.0}]
    body = {"field": records}
    assert tables.bundle(body) == tables.bundle(body)
    with zipfile.ZipFile(io.BytesIO(tables.bundle(body))) as z:
        raw = z.read("field.csv").decode("utf8")
        rows = list(csv.DictReader(io.StringIO(raw)))
    assert rows == [
        {"field": "'=A1", "score": "-0.125"},
        {"field": "'  @SUM(0)", "score": "0.0"},
    ]
    with pytest.raises(ValueError, match="member"):
        tables.bundle({"../field": records})
    with pytest.raises(ValueError, match="rectangular"):
        tables.csv_bytes([*records, {"score": 3}])
    out = tmp_path / "table.zip"

    def mock(dest, label, root, pin):
        dest["field"].extend(records)

    monkeypatch.setattr(tables, "panel", mock)
    trial = ("alpha", tmp_path, "pin")
    a = tables.run(out, [trial])
    assert a["rows"] == {"field": 2} and a == tables.run(out, [trial])
    with pytest.raises(ValueError, match="Distinct"):
        tables.run(out, [trial, trial])
    out.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="unused"):
        tables.run(out, [trial])


def test_all_event_and_target_rows_including_deployments_without_support():
    score = {
        "nmse": 0.4,
        "effects": {"A": {"nmse": 0.6}, "B": {"nmse": 0.7}},
        "events": {
            "1": {
                "route": "numerical",
                "nmse": 0.4,
                "supported": False,
                "fallback": True,
                "issues": ["domain"],
                "rejected": 2,
                "targets": {"a": 0.5, "b": 0.3},
            }
        },
    }
    profile = {
        "model": "123",
        "training_nmse": 0.01,
        "formal": True,
        "total_calls": 122,
        "total_starts": 4,
        "added_starts": 3,
    }
    fit, events, targets = tables.fit_rows(
        {"system": "example"}, "compact.s1", score, profile
    )
    assert fit["calls"] == 122 and fit["starts"] == 4 and fit["formal"]
    assert [t["nmse"] for t in targets] == [0.5, 0.3]
    assert events[0]["route"] == "numerical" and not events[0]["supported"]
    assert events[0]["primary_failure"] and events[0]["slot"] == "1"
    assert fit["effect_b_nmse"] == 0.7


def test_difference_and_nonidentifiable_ratio_are_distinct():
    row = {
        "sensitivity": {
            "relative": None,
            "valid": 0,
            "absolute": [0, 0.4],
            "leave_range": [0.3, 0.8],
        },
        "mean_change": 0.3,
        "median_change": 0.1,
        "relative": None,
        "material": {"harm": 1},
        "outcome": {"loss": 1},
    }
    rows = list(
        tables.comparison_rows(
            "combined-routed", dict.fromkeys(("nmse", "A", "B"), row)
        )
    )
    assert len(rows) == 3 and rows[0]["method"] == "combined"
    assert rows[1]["mean_difference"] == 0.3 and rows[0]["relative_lower"] is None
    assert rows[2]["harm"] == 1 and rows[2]["gain"] == 0
