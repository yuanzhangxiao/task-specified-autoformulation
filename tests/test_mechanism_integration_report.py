"""Protect the output boundary of the nine-system presentation."""

import csv
import io
import json
from pathlib import Path

import pytest

from scripts.mechanism_integration import report


def test_external_strings_cannot_terminate_the_data_element():
    text = "</ScRipT><script>alert(1)</script> & <unsafe>"
    source = {"k": [text, "/* CSS */", "/* DATA */", "→"]}
    page = report.html(source)
    assert text not in page
    assert page.lower().count("</script>") == 2
    assert "default-src 'none'" in page
    assert "<script src" not in page
    body = page.split('<script id="atlas" type="application/json">', 1)[1]
    assert json.loads(body.split("</script>", 1)[0]) == source
    assert "dataset.smoke" not in page
    assert "dataset.smoke" in report.html(source, smoke=True)
    with pytest.raises(ValueError):
        report.html({"value": float("inf")})


def test_csv_roundtrips_numeric_results_and_protects_labels():
    strings = [" @cmd", "\t+123", "=something", "-1+2", 'quote,\r\n"comma"']
    result = report.csv_text(
        [{"column": key, "slope": -1.2, "missing": None} for key in strings]
    )
    rows = list(csv.DictReader(io.StringIO(result, newline="")))
    assert [r["column"] for r in rows] == ["'" + s for s in strings[:-1]] + strings[-1:]
    assert all(r["slope"] == "-1.2" and r["missing"] == "" for r in rows)


def test_wrong_sensor_record_cannot_inform_a_frozen_selection(monkeypatch, tmp_path):
    def substitute(path: Path, pin: str) -> dict:
        if pin == "source":
            return {
                "systems": {
                    "new": {
                        "packet": "some",
                        "cards": {
                            "algorithm": {
                                "training": "old",
                                "interpretation": "fixed",
                                "measurement": "panel",
                            }
                        },
                    }
                }
            }
        assert pin == "panel"
        return {"selection": "different", "interpretation": "fixed"}

    monkeypatch.setattr(report.ids, "read", substitute)
    with pytest.raises(ValueError, match="Different measurement"):
        report.report_data(tmp_path, "source")
