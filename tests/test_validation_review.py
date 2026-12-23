"""The validation report has no construction, selection or fitting entry point."""

import csv
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import score
from scripts.validation_review import __main__ as viewer
from scripts.validation_review import export, replay, study
from tests.test_formal_evaluation import _input, _issued


def test_compare_training_scale_and_target_order():
    a = np.array([[2.0, 3.0], [5.0, 9.0]])
    b = {"one": [1, 9], "two": [2, 6]}
    assert replay._compare(a, b, ["two", "one"], {"one": 2, "two": 3}) == 1


@pytest.mark.parametrize(
    ("other", "order", "sd"),
    [
        ([[1]], ["x"], 1),
        ([[1], [2]], ["x"], 0),
        ([[1], [2]], ["x", "x"], 1),
        ([[1], [float("nan")]], ["x"], 1),
    ],
)
def test_compare_invalid_trajectories(other, order, sd):
    with pytest.raises(ValueError):
        replay._compare(np.array(other), {"x": [1, 2]}, order, {"x": sd})


def _example():
    method, rows, public, _ = _input()
    item = method["tasks"]["example"] | {"interface": "example", "assumptions": []}
    receipts = _issued(method, public)["predictions"]["opaque"]
    report = score.task(item, rows, receipts)
    sample = public["batch"]["opaque"]
    return study._case(item, rows, report, report, sample, sample)


def test_observation_pairing_and_accounting():
    case = _example()
    model = {
        "equations": {"states": ["x"]},
        "model": "persist",
        "grid_gap_sd": [0] * len(case["events"]),
        "alternate_gap_sd": [0] * len(case["events"]),
    }
    v = {"case": case, "other": case}
    desc = study.describe(v)
    assert desc["matching_partition"]
    assert desc["validation_panels"] == 1
    assert desc["events_once_per_validation_panel"] == len(case["events"])
    assert not study.describe({**v, "different": case | {"panel": "elsewhere"}})[
        "matching_partition"
    ]
    tables = export.tables(v, dict.fromkeys(v, model))

    def records(name):
        return list(csv.DictReader(io.StringIO(tables[name + ".csv"])))

    assert (
        sum(q["scored"] == "True" for q in records("forecasts"))
        == desc["scored_samples"]
    )
    assert len(records("targets")) == desc["histories"]
    assert len(records("features")) == case["counts"]["individual"][1] * 2
    assert all(e["fallback"] == "True" for e in records("events"))
    assert records("variants")[0]["variant"] == "case"


def test_external_input_overlap_is_not_a_repeated_request():
    row = {"time": [0, 1], "inputs": {"x": [1, 2]}, "initial": {"y": 2}}
    old = [{"schedule": row}]
    assert study._comparison({"schedule": row | {"initial": {"y": 4}}}, old) == {
        "seen_inputs": True,
        "seen_schedule": False,
    }


def test_missing_component_of_a_physical_feature():
    diag = {
        "targets": ["y"],
        "shapes": [{"row": 0, "output": 0, "tests": {"high_level": {"ok": True}}}],
    }
    with pytest.raises(ValueError, match="Incomplete"):
        study._groups(diag)


def test_refuse_nonvalidation_batch_before_opening_answers(tmp_path, monkeypatch):
    def read(path, expected):
        assert path.name == "commitments.json"
        return {"split": "test"}

    monkeypatch.setattr(study.ids, "read", read)
    monkeypatch.setattr(study.freeze, "load", lambda *_: {})
    with pytest.raises(ValueError, match="validation release"):
        study.load(tmp_path, tmp_path, dict.fromkeys(study.PINS, "unused"))


def test_reject_unmatched_audit(tmp_path):
    plan = ids.write(tmp_path / "plan.json", {"split": "val", "commitments": {}})
    receipt = ids.write(tmp_path / "summary.json", {"plan": plan[ids.DIGEST]})
    data = {"pins": dict.fromkeys(study.PINS, receipt[ids.DIGEST]), "summary": {}}
    with pytest.raises(ValueError, match="Independent audit"):
        viewer._audit(tmp_path, data, {})


def test_portable_viewer_and_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(viewer, "HERE", tmp_path)
    (tmp_path / "index.html").write_text("%%DATA%%\n%%CODE%%")
    (tmp_path / "viewer.js").write_text("const stub=0;")
    data = {"name": "</script><script>no</script>"}
    page = viewer._viewer(data)
    assert "</script>" not in page
    assert json.loads(page.splitlines()[0]) == data
    out = tmp_path / "packet"
    result = viewer._save(out, {"REPORT.html": page})
    with ZipFile(out / "VALIDATION.zip") as archive:
        assert archive.read("REPORT.html").decode() == page
    assert result == viewer._save(out, {"REPORT.html": page})
    with pytest.raises(ValueError, match="new output directory"):
        viewer._save(out, {"REPORT.html": page + "changed"})
