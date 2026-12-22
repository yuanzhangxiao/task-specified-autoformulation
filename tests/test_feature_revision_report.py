"""The offline evidence must expose changes without inventing extra forecasts."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.feature_revision import readable, report


def _case(when):
    return {
        "shapes": [
            {
                "row": 0,
                "output": 0,
                "tests": {
                    "high_time": {
                        "observed": 3,
                        "predicted": when,
                        "ok": when is not None and abs(when - 3) <= 1,
                        "tolerance": 1,
                    }
                },
                "patterns": {},
            }
        ]
    }


def test_report_records_no_predicted_peak_and_exact_boundary():
    before = _case(None)
    after = _case(4)
    assert report._motions(before) == [[0, 0, "high_timing"]]
    assert report._measurements(before)["0/0"]["high_time"] == [3, None, 1, False]
    assert report._measurements(after)["0/0"]["high_time"] == [3, 4, 1, True]
    assert report._motions(after) == []
    paired = {
        "gained": [[0, 0, "high_timing"]],
        "lost": [],
        "any_gained": [[0, 0, "high_timing"]],
        "any_lost": [],
    }
    item = {
        "scores": {"incumbent": before, "trial": after | {"paired": paired}},
        "arms": {"first": "trial", "ordinary": "incumbent"},
        "rows": ["schedule"],
        "targets": ["T"],
    }
    test = ("fitted", "v0", "variant", "full")
    assert list(report._transitions(*test, "ordinary", item)) == []
    (row,) = list(report._transitions(*test, "first", item))
    assert row["same_change_with_any_matching_turn"]
    assert row["before"]["high_time"]["predicted"] is None
    assert row["after"]["high_time"]["ok"]
    assert not row["same_change_at_90_and_110_percent"]
    assert report._by_feature(before, after)["high_timing"]["stable_gains"] == 0
    clear = report._by_feature(before, _case(3))["high_timing"]
    assert clear["stable_gains"] == clear["gains"] == 1
    assert report._by_feature(_case(3), before)["high_timing"]["stable_losses"] == 1
    with pytest.raises(ValueError, match="features"):
        report._by_feature(before, {"shapes": []})


def test_trigger_summary_does_not_count_an_unavailable_adapter_as_success():
    assert report._eligibility(None) == "unavailable"
    assert report._eligibility({"report": _case(3)}) == "no_miss"
    missed = _case(None)
    assert report._eligibility({"report": missed}) == "single"
    missed["shapes"].append(missed["shapes"][0] | {"row": 1})
    assert report._eligibility({"report": missed}) == "repeated"


def test_recurrence_pairs_only_the_same_task_output_and_feature(tmp_path):
    item = {"task": "a", "output": "x", "kind": "end", "missed": False, "changed": []}
    repeated = item | {"category": "repeated", "missed": True}
    items = [
        repeated,
        item | {"category": "once"},
        item | {"category": "none"},
        repeated | {"kind": "low_height"},
        repeated | {"output": "y"},
        repeated | {"task": "b"},
        item | {"task": "b", "category": "unavailable"},
        item | {"output": "y", "category": "unmeasured"},
    ]
    table = {
        "evidence": "run",
        "summary": {"incumbent": {"counts": {"identified": len(items)}}},
    }
    assert report._supplements(tmp_path, "omitted", table) == {}
    sealed_write(
        tmp_path / "results/recurrence.json",
        {
            "features": items,
            "groups": report.recurrence.summarize(items),
            "evidence": "run",
            "source": report.detached._digest(Path(report.recurrence.__file__)),
        },
    )
    assert report._supplements(tmp_path, "fitted", table) == {}
    out = report._supplements(tmp_path, "omitted", table)
    assert out["overlap"] == {
        "eligible": 4,
        "matched": 1,
        "other": {"missed": 0, "total": 2},
        "repeated": {"missed": 1, "total": 1},
    }
    with pytest.raises(ValueError, match="recurrence"):
        report._supplements(tmp_path, "omitted", table | {"evidence": "other"})


def test_further_comparison_requires_matching_scores(tmp_path):
    counts = {"events": 2, "identified": 7}
    sealed_write(
        tmp_path / "results/fitted-further.json",
        {
            "counts": counts,
            "earlier": "base",
            "cost_increase": {"calls": 10, "fits": 1},
            "variants": {"mean": 0.2},
            "changes": [],
            "implementation": report.detached._digest(Path(report.further.__file__)),
        },
    )
    table = {"artifact_sha256": "base", "summary": {"second": {"counts": counts}}}
    out = report._supplements(tmp_path, "fitted", table)["continuation"]
    assert out["changes"] == 0 and out["cost"]["fits"] == 1
    with pytest.raises(ValueError, match="depth"):
        report._supplements(tmp_path, "fitted", table | {"artifact_sha256": "other"})


def test_display_verifies_curve_against_unrounded_receipt(tmp_path):
    key = "incumbent"
    f = tmp_path / "issued" / "full" / "packet"
    f.mkdir(parents=True)
    values = {"predicted": {"T": [0.1, 3.000000009, 0.1]}}
    sealed_write(f / (content_hash([key, 0]) + ".json"), {"value": values})
    score = _case(None) | {
        "digest": content_hash([values]),
        "paired": {},
        "events": {},
        "fallback": [],
    }
    stats = {
        "rows": ["e"],
        "targets": ["T"],
        "scales": {"T": 1.0},
        "public": "packet",
        "scores": {key: score},
    }
    row = {"deletion": None, "arms": {}}
    data = report._entry(tmp_path, "full", stats, row, {}, None)
    assert data["data"][key]["curves"]["T"] == [[0.1, 3.00000001, 0.1]]
    score["digest"] = "incorrect"
    with pytest.raises(ValueError, match="receipt"):
        report._entry(tmp_path, "full", stats, row, {}, None)


def test_deterministic_review_archive_and_embedded_labels(tmp_path):
    value = {"signal": "</script><x>"}
    body = report.safe_json(value)
    assert "</script" not in body and json.loads(body) == value
    template = report.TEMPLATE.read_text()
    assert template.count("__REVIEW_DATA__") == 1
    (tmp_path / "a.html").write_text(template.replace("__REVIEW_DATA__", body))
    (tmp_path / "b").write_text("example")
    path = tmp_path / "feature-revision-review.zip"
    report._bundle(tmp_path, ["b", "a.html"])
    expected = path.read_bytes()
    report._bundle(tmp_path, ["a.html", "b"])
    assert path.read_bytes() == expected
    with ZipFile(path) as z:
        assert z.read("b") == b"example"
    for names in (["b", "b"], ["../bad"]):
        with pytest.raises(ValueError, match="Unsafe"):
            report._bundle(tmp_path, names)


def test_shortened_readout_is_exact_even_with_piecewise_notation():
    expr = "tanh((q1 + 1234.5678912345 * (q4 * q6)))"
    val = "(" + expr + " - " + expr + ")"
    eq = {
        "dynamics": [f"dq1/ds = {val} + {val}", f"dq2/ds = {expr} + 1"],
        "outputs": [f"y1 (f) = ((1<=q1)?{val}:0)"],
    }
    tiny = readable.shorten(eq)
    assert len(tiny["shared"]) >= 1
    for key in ("dynamics", "outputs"):
        lines = tiny[key]
        for assignment in reversed(tiny["shared"]):
            name, expression = assignment.split(" = ", 1)
            lines = [line.replace(name, expression) for line in lines]
        assert lines == eq[key]
    assert readable.shorten(eq | {"edits": ["shared5 = 42"]}) == {}
    with pytest.raises(ValueError, match="Unbalanced"):
        readable.shorten(eq | {"outputs": ["z = (x + 4"]})
    with pytest.raises(ValueError, match="formula"):
        readable.shorten(eq | {"outputs": ["x"]})
