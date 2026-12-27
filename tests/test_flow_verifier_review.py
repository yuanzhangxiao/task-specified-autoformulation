"""A scientific hypothesis stays provisional after matching measured behavior."""

import hashlib
import zipfile

import pytest

from scripts.flow_verifier import report, tradeoff


def test_presentation_filter_replaces_open_lead_without_editing_forecast():
    measured = {"peak": 2.0, "fraction": 0.8}
    fit = {"peak": 0.2, "fraction": 0.15}
    step = {
        "established": -1,
        "source": "a",
        "target": "b",
        "on": 3,
        "off": 0,
        "base": 0,
        "end": 1,
        "raw": measured,
        "adjusted": measured,
    }
    pool = {
        "observations": [step],
        "models": {
            "s": {"returns": [dict(step)]},
            "v": {"returns": [step | {"raw": fit}]},
        },
    }
    row = {
        "pool": "abc",
        "system": "unnamed",
        "panel": "demo",
        "name": "example",
        "lead": "s",
        "lead_grade": "provisional",
        "lead_nmse": 0.25,
        "forecast": "s",
    }
    comparison = {
        "choice": {"key": "v", "loss": 0.35},
        "previous": {"key": "s"},
        "status": "provisional",
        "feasible_before": 2,
        "feasible_after": 1,
    }
    evidence = {
        "driver": "a",
        "output": "b",
        "informative": 1,
        "uncertain": 0,
        "opposite": 0,
        "unclear": 0,
        "reproduced": 1,
        "failed_steps": [],
    }
    comparison["all_observations"] = {
        "s": {
            "responses": [
                evidence | {"unclear": 1, "reproduced": 0, "failed_steps": [0]}
            ]
        },
        "v": {"responses": [evidence]},
    }
    sheets = {"decisions": [row]}
    results = tradeoff.attach({"abc": pool}, {"abc": comparison}, sheets)
    assert row["lead"] == row["forecast"] == "s"
    assert row["presentation"] == "replaced"
    assert row["after_filter"] == "provisional"
    assert results["demo"]["paired_steps"] == 1
    assert results["demo"]["replacement"]["raw_median_peak_ratio"] == 0.1
    assert results["demo"]["replacement"]["matched"] == 1
    comparison["choice"] = None
    comparison["status"] = "withheld"
    out = tradeoff.attach({"abc": pool}, {"abc": comparison}, sheets)
    assert out["demo"]["paired_steps"] == 0
    assert row["new_lead_nmse"] is None
    with pytest.raises(ValueError, match="endorsement"):
        tradeoff.comparisons(row | {"lead_grade": "supported"}, comparison)


def test_no_support_from_impossible_measured_peak():
    x = {"peak": 0.0, "fraction": None}
    with pytest.raises(ValueError, match="excursion"):
        tradeoff.response_error(x, x)


def test_report_keeps_hostile_text_inert_and_test_code_out():
    data = {"text": "</script><script>throw 7</script>"}
    html = report.page(data)
    assert data["text"] not in html and "\\u003c/script" in html
    assert "async function smoke" not in html
    assert "async function smoke" in report.page(data, True)
    assert "@@CODE@@" not in html and "@@STYLE@@" not in html


def test_evidence_bundle_only_includes_requested_regular_files(tmp_path):
    doc = tmp_path / "note.md"
    doc.write_text("checked")
    unused = tmp_path / "extra"
    unused.write_text("logs")
    digest = report.package(tmp_path, [doc])
    assert digest == report.package(tmp_path, [doc])
    with zipfile.ZipFile(tmp_path / "evidence.zip") as archive:
        assert set(archive.namelist()) == {"note.md", "SHA256SUMS"}
        assert (
            hashlib.sha256(archive.read("note.md")).hexdigest()
            in archive.read("SHA256SUMS").decode()
        )
    link = tmp_path / "shortcut"
    link.symlink_to(unused)
    with pytest.raises(ValueError, match="local file"):
        report.package(tmp_path, [link])
    with pytest.raises(ValueError, match="distinct"):
        report.package(tmp_path, [doc, doc])
