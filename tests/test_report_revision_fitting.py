"""A sealed numerical report keeps every attempt and separates both kinds of start."""

import csv
from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_revision_fitting as report


def _pair():
    return {
        "on": "train_015",
        "off": "train_003",
        "peak_time": 44,
        "onset": 30,
        "observed": 16,
        "predicted": 14,
        "rmse": 0.5,
        "adequate": True,
        "absolute_peaks": {"train_015": {"observed_time": 44, "predicted_time": 45}},
        "conditional": 13,
        "series": {
            "time": [0, 30, 44, 45],
            "observed_on": [26, 26, 42, 41],
            "observed_off": [26] * 4,
            "predicted_on": [26, 26, 40, 41],
            "predicted_off": [26] * 4,
            "conditional": [0, 0, 13, 12],
        },
    }


def _case(start):
    fitted = {
        "eligible": True,
        "passed": True,
        "reliable": False,
        "reasons": [],
        "metrics": {"pairs": [_pair()], "nmse": 0.01, "effective": True},
        "calls": 500,
        "attempts": [{"terminal_matches": False, "stop": "budget", "calls": 500}],
    }
    failed = dict(
        fitted, eligible=False, passed=False, reasons=["<failed>"], metrics=None
    )
    arms = {"pooled": failed, "constrained": fitted, "protected": fitted}
    if start == "warm":
        arms["start"] = dict(fitted, attempts=[], calls=0)
    return {
        "parent_id": "t2-easy-A-05",
        "panel": "t2-easy-A",
        "start": start,
        "form": "both",
        "selected": "protected",
        "task": "t2-easy",
        "changed_input_events": [],
        "arms": arms,
        "scores": {
            "protected": {"nmse": 0.03, "reasons": []},
            "constrained": {"nmse": 42.1, "reasons": ["component domain"]},
        },
    }


def _write(root, results, broken=False):
    plan = sealed_write(root / "plan.json", {})
    frozen = sealed_write(
        root / "frozen.json",
        {"plan": plan["artifact_sha256"], "fits": dict.fromkeys(results, "example")},
    )
    sealed_write(
        root / "summary.json",
        {
            "frozen": "other" if broken else frozen["artifact_sha256"],
            "results": results,
        },
    )


def test_report_separates_starts_and_keeps_excluded_endpoints(tmp_path):
    _write(tmp_path, {k: _case(k) for k in ("warm", "cold")})
    page = report.render(tmp_path).read_text()
    assert "&lt;failed&gt;" in page and "<failed>" not in page
    assert "Calibrated T2" in page and "T2 from ordinary starts" in page
    assert page.count("Model response to input alone") == 4
    assert "train_015 - train_003" in page and "No selection" not in page
    assert "0.03" in page and "<td>42.1</td>" not in page
    assert "http" not in page
    with (tmp_path / "pairs.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 7
    assert sum(r["selected"] == "True" for r in records) == 2
    assert all(r["conditional"] == "13" for r in records if r["arm"] != "pooled")
    assert report.render(tmp_path).read_text() == page


def test_seal_chain_and_duplicate_rejection(tmp_path):
    case = _case("cold")
    _write(tmp_path / "broken", {"a": case}, broken=True)
    with pytest.raises(ValueError, match="frozen"):
        report.render(tmp_path / "broken")
    _write(tmp_path / "duplicate", {"a": case, "b": case})
    with pytest.raises(ValueError, match="Duplicate"):
        report.render(tmp_path / "duplicate")
    case["changed_input_events"] = ["train_015"]
    _write(tmp_path / "other", {"a": case})
    with pytest.raises(ValueError, match="coverage"):
        report.render(tmp_path / "other")


def test_reactor_parent_remains_visible_with_missing_conditional_curve(tmp_path):
    case = _case("cold") | {
        "task": "cstr-easy",
        "form": "direct",
        "selected": None,
        "changed_input_events": ["train_011"],
    }
    case["scores"]["parent"] = {"nmse": 0.001, "reasons": []}
    for arm in case["arms"].values():
        if arm["metrics"]:
            arm["metrics"]["pairs"][0]["series"]["conditional"] = None
    _write(tmp_path, {"reactor": case})
    page = report.render(tmp_path).read_text()
    assert "Model response to input alone" not in page
    assert "Parent omitted NMSE · 0.001" in page
    assert "Reactor controls" in page and "No selection" in page


@pytest.mark.parametrize("issue", ["grid", "reading", "event", "length"])
def test_disallow_mismatched_overlays(issue):
    pair = _pair()
    other = deepcopy(pair)
    if issue == "event":
        other["on"] = "val_000"
    if issue == "grid":
        other["series"]["time"][1] = 29
    if issue == "reading":
        other["series"]["observed_on"][2] = 99
    if issue == "length":
        other["series"]["conditional"].pop()
    with pytest.raises(ValueError):
        report._plots({"pooled": pair, "protected": other}, "pmol/L")


def test_gain_table_checks_fit_seal_and_sign(tmp_path):
    case = _case("warm")
    fit = {"parameters": {"revisionGain0": 3, "revisionGain1": -4}}
    receipt = sealed_write(
        tmp_path / "fits" / "one.json",
        {"result": {"arms": {k: {"fit": fit} for k in case["arms"]}}},
    )
    cases = {"one": case}
    frozen = {"fits": {"one": receipt["artifact_sha256"]}}
    assert "+3.000 / -4.000 / -1.000" in report._gains(tmp_path, cases, frozen)
    with pytest.raises(ValueError, match="calibrated"):
        report._gains(tmp_path, cases, {"fits": {"one": "wrong"}})


def test_paired_plot_uses_reliable_comparison(tmp_path):
    case = _case("warm")
    assert not report._illustration(tmp_path, [case])
    for label in ("constrained", "protected"):
        case["arms"][label]["reliable"] = True
    assert "insulin-response.png" in report._illustration(tmp_path, [case])
    assert (tmp_path / "insulin-response.png").stat().st_size > 1000
