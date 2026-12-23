"""Synthetic numerical checks for the public review exporter."""

from __future__ import annotations

import csv
import io
from copy import deepcopy
from zipfile import ZipFile

import pytest

from scripts.official_test import check_packet, review, study, tables


def _sample():
    item = {
        "event": "test_000",
        "protocol": "small",
        "status": "forecast",
        "model": "the-model",
        "observed": {"height": [3, 5, 1]},
        "predicted": {"height": [0, 3, 5]},
        "start_error": {"height": -3},
        "per_target": {"height": 2.5},
        "rmse": {"height": 10**0.5},
        "nmse": 2.5,
        "fallback": False,
        "schedule": {
            "time": [0, 1, 5],
            "initial": {"height": 3},
            "inputs": {"driver": [1.0, 0.0, 0.0]},
            "auxiliaries": {},
            "covariates": {},
        },
        "overlap": {
            "train": {"seen_inputs": False, "seen_schedule": False},
            "val": {"seen_inputs": True, "seen_schedule": False},
        },
        "criteria": {
            "height": {
                "groups": {"end": {"checks": ["end"], "missed": True}},
                "checks": {
                    "end": {
                        "observed": 1.0,
                        "predicted": 5.0,
                        "ok": False,
                        "tolerance": 1.0,
                    }
                },
            }
        },
    }
    record = {
        "panel": "a",
        "test_panel": "alpha",
        "train": 0.25,
        "validation": 1.25,
        "test": 2.5,
        "paths": "represented",
        "presentation": "single",
        "source": "toy",
        "label": "toy",
        "family": "hills",
        "interface": "toy",
        "conclusion": "unresolved",
        "counts": {
            "complete": [0, 1],
            "individual": [0, 1],
            "contrasts": [0, 0],
            "worst_event": 2.5,
        },
        "formal": {"channels": [{"name": "height", "unit": "m"}]},
        "scales": {"height": 2.0},
        "targets": ["height"],
        "events": [item],
        "contrasts": {"pairs": []},
        "landmarks": [],
    }
    model = {
        "model": "the-model",
        "equations": {"states": ["height"]},
        "grid_gap_sd": [0.0],
        "alternate_gap_sd": [1.0e-8],
    }
    return {
        "cases": {"h": record},
        "models": {"h": model},
        "pulses": {},
        "counts": study.describe({"h": record}),
    }


def _csv():
    files = tables.entries(_sample())
    return [
        list(csv.DictReader(io.StringIO(files[k + ".csv"])))
        for k in ("variants", "events", "targets", "forecasts")
    ]


def test_standard_library_and_deterministic_archive():
    result = check_packet.recalculate(*_csv())
    assert result["samples"] == 2 and result["mean"] == result["panel_mean"] == 2.5
    files = tables.entries(_sample())
    one = review.archive(files)
    assert one == review.archive(dict(reversed(list(files.items()))))
    with ZipFile(io.BytesIO(one)) as z:
        assert set(z.namelist()) == set(files) | {"checksums.json"}


@pytest.mark.parametrize(
    "key,value", [("scored", "True"), ("error", "4"), ("time", "inf")]
)
def test_strict_export_checks(key, value):
    batch = _csv()
    batch[-1][0][key] = value
    with pytest.raises(ValueError):
        check_packet.recalculate(*batch)


def test_grouping_does_not_treat_presentations_as_independent():
    c = _sample()["cases"]["h"]
    b = deepcopy(c)
    b["test"] = 1.5
    b["events"][0]["nmse"] = 1.5
    d = b | {"panel": "b", "test_panel": "beta"}
    desc = study.describe({"one": c, "two": b, "three": d})
    assert desc["panels"] == desc["one_view_events"] == 2
    assert desc["histories"] == 3 and desc["overlap"]["val"]["seen_inputs"] == 3
    z = desc["groups"]["family"]["hills"]
    assert z["test"] == pytest.approx(5.5 / 3) and z["panel_mean"] == 1.75
    with pytest.raises(ValueError, match="Panel"):
        study.describe({"one": c, "two": b | {"test_panel": "other"}})


def test_registered_receipt_and_html_text_only():
    assert study.results()["summary"] == check_packet.SUMMARY
    content = review.html({"untrusted": "</script><script>bad()</script>"})
    assert "DATA_HERE" not in content
    assert "<script>bad()" not in content and r"\u003c/script>" in content


def test_altered_packet_fails_early(tmp_path):
    test = tmp_path / "bad.zip"
    with ZipFile(test, "w") as z:
        z.writestr("checksums.json", '{"test.json":"f"}')
        z.writestr("test.json", "{}")
    with pytest.raises(ValueError, match="Checksum"):
        check_packet.check_file(test)
