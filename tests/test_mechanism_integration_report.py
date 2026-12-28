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


def test_supplements_require_primary_pins_and_both_conditions(monkeypatch, tmp_path):
    data = {
        "source": {"orders": "a", "parity": "b"},
        "systems": {"s": {"cards": {"h": {}}}},
    }
    panel = {"orders": "z", "primary": "z"}
    monkeypatch.setattr(report.ids, "read", lambda path, tag: panel)
    with pytest.raises(ValueError, match="unit panel"):
        report.supplements.scalings(tmp_path, "audit", data)
    with pytest.raises(ValueError, match="allocation panel"):
        report.supplements.allocations(tmp_path, "audit", data)
    with pytest.raises(ValueError, match="expansion panel"):
        report.supplements.specificity(tmp_path, "audit", data)
    panel.update(primary="b", assessment={})
    with pytest.raises(ValueError, match="conditions"):
        report.supplements.allocations(tmp_path, "audit", data)


def test_broad_search_tables_require_the_same_fit_and_each_event(tmp_path):
    model = {"digest": "ref", "additional_starts": 0}
    panel = {
        "source": {"parity": "parent"},
        "systems": {
            "s": {
                "cards": {"m": {"strategies": {"revision": model}}},
                "validation": [{"name": "v", "models": {"m/revision": {"nmse": 0.3}}}],
            }
        },
    }
    entry = {
        "fit": "ref",
        "events": {"v": 0.3},
        "validation": 0.3,
        "training_loss": 0.1,
        "grade": "supported",
        "starts": 0,
        "endorsed": False,
        "new": None,
        "n_new_passed": 0,
    }
    row = {"comparison": None, "models": {"specific": entry, "broad": entry}}
    record = {"primary": "parent", "summary": {"m": {}}, "cases": {"m": {"s": row}}}
    pin = report.ids.write(tmp_path / "specificity/results.json", record)[
        report.ids.DIGEST
    ]
    extra = report.supplements.specificity(tmp_path, pin, panel)
    table = report.supplements.specificity_rows(extra)
    assert len(table) == 2 and all(
        r["validation_nmse"] == 0.3 and not r["calls"] for r in table
    )
    for bad in ({"digest": "other"}, {"additional_starts": 20}):
        saved = dict(model)
        model.update(bad)
        with pytest.raises(ValueError, match="Different expansion reference"):
            report.supplements.specificity(tmp_path, pin, panel)
        model.update(saved)
    panel["systems"]["s"]["validation"][0]["models"]["m/revision"]["nmse"] = 0.2
    with pytest.raises(ValueError, match="Different expansion reference"):
        report.supplements.specificity(tmp_path, pin, panel)


def test_supplements_check_overlapping_fits_and_forecasts(monkeypatch, tmp_path):
    original = {
        "name": "move",
        "models": {"h/initial": {"nmse": 0}, "h/revision": {"nmse": 0}},
    }
    strategies = {k: {"digest": "fit"} for k in ("initial", "revision")}
    case = {"validation": [original], "cards": {"h": {"strategies": strategies}}}
    data = {"source": {"parity": "p"}, "systems": {"s": case}}
    values = {"fit": "fit", "events": {"move": 0}}
    options = {"stop": values, "spend": dict(values)}
    item = {"paired": {"s": options}, "training": {"s": {"trigger": True}}}
    panel = {"primary": "p", "assessment": {"h": item}}
    monkeypatch.setattr(report.ids, "read", lambda path, tag: panel)
    assert report.supplements.allocations(tmp_path, "tag", data) == panel["assessment"]
    for key, value in (("fit", "other"), ("events", {"move": 0.1})):
        options["spend"] = values | {key: value}
        with pytest.raises(ValueError, match="forecasts"):
            report.supplements.allocations(tmp_path, "tag", data)


def test_exports_include_only_linked_coordinates_and_exact_positive_bounds():
    bound = {
        "error": {"exact": "1/3", "value": 1 / 3},
        "fraction_of_range": None,
        "gain_at_floor": None,
        "attained": False,
        "witness": [{"index": -1}, {"event": "a", "sample": 2}],
    }
    record = {"hidden": {"fixed": bound, "relaxed": None}}
    sensors = {"seen": {"coordinates": record}, "unknown": {"coordinates": {}}}
    rows = report.supplements.unit_rows({"s": {"hybrid": sensors}})
    assert len(rows) == 1 and rows[0]["exact_error_floor"] == "1/3"
    assert not rows[0]["attained"] and rows[0]["at_samples"] == "a[2]"
    assert rows[0]["gain_lower"] is None


def test_uniform_schedules_tally_extra_work_and_supported_results():
    data = {
        "policies": {
            "uniform": {
                "weights": {"a": 0.5, "b": 0.5},
                "mean": 1.5,
                "passed": 0.5,
                "endorsed": 0,
            }
        },
        "paired": {
            k: {
                "stop": {"starts": 0, "passed": False, "endorsed": False},
                "spend": {"starts": 20, "passed": k == "b", "endorsed": False},
            }
            for k in "ab"
        },
        "second_calls": {"a": 123, "b": 124},
        "comparisons": {
            "schedules": [
                {"extended": [k], "mean": v} for k, v in zip("ab", (1, 2), strict=True)
            ]
        },
    }
    table = report.supplements.allocation_rows({"h": data})
    assert table["allocation.csv"][0]["numerical_calls"] == 123.5
    assert [z["executable_checks"] for z in table["schedules.csv"]] == [0, 1]
    assert all(z["starts"] == 20 for z in table["schedules.csv"])
