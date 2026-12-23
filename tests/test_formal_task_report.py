"""The review packet preserves denominators, full curves and open-loop inputs."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.formal_tasks import example, guide, observed, prepare, report, tables
from tests.test_formal_task_assessment import _example


def _data():
    rows, curves, scores = _example()
    return rows, {
        "name": "signals",
        "stats": {"parent": scores, "final": scores},
        "curves": {"parent": curves, "final": curves},
        "scales": {"y": 1.0},
        "review": {"cost": [0, 0, 0, 0]},
        "panel": "one",
        "probes": [],
        "differences": {"parent": observed.compare(scores, scores)},
    }


def test_graph_changes_respect_alternatives_and_exclusions():
    a = ["u", "p", "path"]
    b = ["u", "q", "path"]
    c = ["v", "q", "initial"]
    d = ["v", "p", "memory"]
    previous = {
        "paths": "represented",
        "required": [[b, a]],
        "excluded": [],
        "possible": [a, c],
    }
    current = previous | {"required": [[a, b]]}
    check = tables.changed_clauses(previous, current)
    assert not check["changed"] and check["earlier_under_current"] == "represented"
    new = current | {"excluded": [c]}
    check = tables.changed_clauses(previous, new)
    assert check["earlier_under_current"] == "inspect_possible_excluded_route"
    check = tables.changed_clauses(previous, new | {"required": [[a, b], [d]]})
    assert check["earlier_under_current"] == "missing_required_route"
    assert check["earlier_missing"] == [(tuple(d),)]
    assert check["earlier_possible_exclusions"] == [tuple(c)]


def test_new_document_without_a_builtin_mapping_can_be_compiled(tmp_path):
    src, root = tmp_path / "example", tmp_path / "output"
    example.write(src)
    example.write(src)
    catalog = src / "example.json"
    public = src / "inputs"
    with pytest.raises(ValueError, match="Unreviewed"):
        prepare.prepare(root, public)
    record = prepare.prepare(root, public, catalog)
    assert record["documents"] == record["semantics"] == 1
    assert record["events"] == 4
    guide_text = guide.render(root / "compiled", record)
    assert "`u` must reach `y`" in guide_text
    with pytest.raises(ValueError, match="Different formal task count"):
        guide.render(root / "compiled", record | {"semantics": 2})
    catalog.write_text("changed")
    with pytest.raises(ValueError, match="Changed sample catalog"):
        example.write(src)


def test_export_counts_once_per_output_and_includes_time_zero():
    rows, q = _data()
    forecasts = list(tables.forecasts(q, rows))
    assert len(forecasts) == sum(len(v["time"]) for v in rows)
    assert sum(not r["scored"] for r in forecasts) == 2
    assert all(r["observed"] == r["final"] for r in forecasts)
    ids = [r["trajectory_id"] for r in rows]
    flags = list(tables.feature_checks(q, ids))
    assert (
        len(flags) == 2 * observed.joint_counts([q["stats"]["final"]])["individual"][1]
    )
    assert len(list(tables.events(q))) == len(ids)
    assert len(list(tables.interventions(q))) == 2
    assert tables.totals({"one": q})["informative_same_aux"] == 0


@pytest.mark.parametrize("shift", [False, True])
def test_repair_checks_track_one_response_and_the_issued_model(tmp_path, shift):
    focus = {
        "driver": "u",
        "target": "y",
        "on": "a",
        "off": "b",
        "start": 1,
        "peak_time": 3,
        "observed": 5,
        "rms": 3,
    }
    pair = focus | {"predicted": 5, "rmse": 0, "adequate": True, "start": 1 + shift}
    audits = [
        {"id": "a", "nmse": 0.01, "contrast": pair, "violations": ["coarse_response"]},
        {"id": "b", "nmse": 0.02, "contrast": pair, "violations": []},
        {"id": "c", "nmse": None, "contrast": None, "violations": ["no_report"]},
    ]
    result = {
        "recovery": {"focus": focus},
        "rule": {"choice": "b"},
        "slots": [{"offer": None, "tag": "focused0", "audits": audits}],
    }
    decision = sealed_write(
        tmp_path / "runs" / "packet" / "decision.json",
        {"public": "packet", "result": result},
    )
    selection = sealed_write(
        tmp_path / "packet" / "selection.json",
        {"revision": decision["artifact_sha256"]},
    )
    row = {
        "review": {"focus": focus},
        "public": "packet",
        "selection": selection["artifact_sha256"],
    }
    with pytest.raises(ValueError, match="selected model"):
        report._attempts(tmp_path, row | {"selection": "different"})
    if shift:
        with pytest.raises(ValueError, match="another response"):
            report._attempts(tmp_path, row)
        return
    trials = report._attempts(tmp_path, row)
    assert [t["selected"] for t in trials] == [False, True, False]
    assert [t["response_passed"] for t in trials] == [True, True, None]
    assert trials[0]["violations"] == "coarse_response"
    view = {"name": "task", "review": {"focus": focus | {"driver": "force"}}}
    public = list(report._repair_table([view | {"repairs": trials}]))
    assert [r["driver"] for r in public] == ["force"] * 3


def test_data_is_never_executable_markup_or_a_sheet_formula():
    text = "</script><script>alert(1)</script>"
    html = report.html({"sample": text})
    assert text not in html
    assert r"\u003c/script\u003e" in html
    buf = report._csv([{"key": "=cmd()", "score": -1.2}])
    assert list(csv.DictReader(io.StringIO(buf))) == [
        {"key": "'=cmd()", "score": "-1.2"}
    ]


def test_rebuild_checks_archive_and_refuses_to_overwrite_different_result(
    tmp_path, monkeypatch
):
    assets = {
        "REPORT.html": "sample",
        "variants.csv": "v",
        "summary.json": "{}",
        "README.md": "Notes",
        "TASKS.md": "Role definitions",
        "requests/0.json": json.dumps([]),
    }
    monkeypatch.setattr(report, "_entries", lambda *_: assets.items())
    out = tmp_path / "report"
    args = Path("study"), tmp_path / "inputs", out
    s = report.deliver(*args)
    assert s == report.deliver(*args)
    with ZipFile(out / "REVIEW.zip") as z:
        assert z.testzip() is None
        assert len(z.read("checksums.txt").splitlines()) == len(assets)
    assets["REPORT.html"] = "changed"
    with pytest.raises(ValueError, match="new output"):
        report.deliver(*args)
    assert (out / "REPORT.html").read_text() == "sample"
    with pytest.raises(ValueError, match="Separate reports"):
        report.deliver(args[0], args[1], args[1] / "x")
