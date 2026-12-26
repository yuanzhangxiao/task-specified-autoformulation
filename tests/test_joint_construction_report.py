"""Paired comparisons and the signed-equation viewer on small invented examples."""

from __future__ import annotations

import csv
import json
from copy import deepcopy

import pytest

from scripts.joint_construction import diagnostics, history, replay, report
from tests.test_feedback_paths_campaign import brief
from tests.test_joint_construction_bounds import rows


def test_old_hybrid_partition_excludes_other_decisions_and_preserves_total():
    def case(fit, n, supported, switch, before, after):
        return {
            "arm": "H",
            "system": "X",
            "fit": fit,
            "scored_on": "omitted" if fit != "full" else "reconstruction",
            "n_events": n,
            "before_nmse": before,
            "after_nmse": after,
            "switched": switch,
            "before_pass": supported,
            "after_pass": supported,
        }

    ledger = [
        case("A", 2, True, False, 2.0, 2.0),
        case("B", 1, False, True, 3.0, 6.0),
        case("full", 3, False, True, 4.0, 0.5),
    ]
    shifts = [
        ("X", "a", False, True, 1.0, 1.0),
        ("X", "b", False, True, 3.0, 3.0),
        ("X", "c", True, False, 3.0, 6.0),
    ]
    audit = history.explain(ledger, shifts)
    assert audit["decisions"] == 3 and audit["hybrid_assignments"] == 2
    assert audit["attributed_increase"] == pytest.approx(1)
    assert audit["affected_events"] == 1
    groups = history.partition(ledger, audit)
    assert [(g["events"], g["after_nmse"]) for g in groups] == [(2, 2.0), (1, 6.0)]
    with pytest.raises(ValueError, match="duplicated"):
        history.explain(ledger, shifts + shifts[:1])
    with pytest.raises(ValueError, match="arithmetic"):
        history.explain(ledger, [(*shifts[0][:-1], 3.0), *shifts[1:]])
    with pytest.raises(ValueError, match="Incomplete"):
        history.partition(ledger[1:], audit)
    with pytest.raises(ValueError, match="Bad previous"):
        history.partition([*ledger, ledger[1]], audit)


def test_validation_partition_includes_failed_science_and_checks_full_denominator():
    def scores(a, b, c=0.0):
        return {
            "systems": {
                "one": {"validation": a, "supported": True},
                "two": {"validation": b, "supported": b < 1},
                "three": {"validation": c, "supported": False},
            },
            "mean": (a + b + c) / 3,
        }

    table = {"H": scores(0.01, 3.0, 1.0), "J": scores(0.02, 0.9, 0.8)}
    parts = diagnostics.partition(table, "H", "J")
    assert [r["systems"] for r in parts] == ["one", "two", "three"]
    assert parts[0]["contribution"] < 0
    assert sum(p["contribution"] for p in parts) == pytest.approx(2.29 / 3)
    table["H"]["mean"] = 100
    with pytest.raises(ValueError, match="arithmetic"):
        diagnostics.partition(table, "H", "J")
    table["J"]["systems"].pop("two")
    with pytest.raises(ValueError, match="complete policy"):
        diagnostics.partition(table, "H", "J")


def test_renaming_preserves_roles_and_masks_prose_units_and_channel_names():
    b = brief()
    source = rows()
    copy = deepcopy(source)
    masked, other = replay.rename(b, source)
    assert masked.text == ""
    assert set(masked.keys) == set(b.keys)
    assert not set(masked.keys.values()).intersection(b.keys.values())
    assert other[0]["targets"][masked.keys["y1"]] == source[0]["targets"]["position"]
    assert other[1]["inputs"][masked.keys["u1"]] == source[1]["inputs"]["drive"]
    assert (
        other[0]["auxiliaries"][masked.keys["u2"]] == source[0]["auxiliaries"]["load"]
    )
    assert all(c.unit == "unit" for c in masked.task.channels)
    assert masked.task.mechanisms[0].source == masked.keys["u1"]
    assert masked.task.mechanisms[0].target == masked.keys["y1"]
    assert copy == source and b.text


def test_report_labels_are_inert_and_strict():
    tag = '</script><img src=bad onerror="example;">①&'
    values = {"label": tag, "pointer": "/*REPORT_JS*/"}
    encoded = report.encode(values)
    assert json.loads(encoded) == values
    assert "<" not in encoded and "&" not in encoded
    assert encoded in report.render(values) and tag not in report.render(values)
    with pytest.raises(ValueError):
        report.encode([float("inf")])
    text = diagnostics.csv_table([{"count": 5, "name": " =2+2", "loss": -2.0}])
    assert next(csv.DictReader(text.splitlines())) == {
        "count": "5",
        "name": "' =2+2",
        "loss": "-2.0",
    }


def test_equation_review_must_match_task_slot_and_fitted_parameters():
    p = {
        "key": "x",
        "choices": {"f": {"key": "a"}, "g": {"key": "a"}},
        "models": {"a": {"findings": []}},
        "records": {
            "a": {
                "option": {"model": "graph", "label": "example", "origin": "algorithm"},
                "result": {"theta": [1.0]},
            }
        },
    }
    eq = {
        "tasks": {
            "x": {"equations": {"a": {"model": "graph", "render": {}, "theta": [1.0]}}}
        }
    }
    row = {
        "key": "x",
        "slot": "a",
        "joint": "unresolved",
        "reason": "unknown",
        "requirements": {},
        "weak_effect": False,
        "mode": "audited_field",
    }
    audit = {"tasks": {"x": {"a": row}}}
    assert report.grade_join(p, eq, audit)["a"]["public"]["joint"] == "unresolved"
    with pytest.raises(ValueError, match="Incomplete"):
        report.grade_join(p, eq, {"tasks": {"x": {}}})
    row["slot"] = "b"
    with pytest.raises(ValueError, match="Wrong"):
        report.grade_join(p, eq, audit)
    row["slot"] = "a"
    eq["tasks"]["x"]["equations"]["a"]["theta"] = [5.0]
    with pytest.raises(ValueError, match="changed"):
        report.grade_join(p, eq, audit)


def test_curve_join_requires_unique_ids_with_matching_curves():
    q = {"slot": "s", "schedule": {"time": [0.0, 1.0], "inputs": {}}}
    truth = {"slot": "s", "event": "step", "targets": {"x": [0.0, 1.0]}}
    curve = {"selected": "f", "curve": {"targets": {"x": [0.0, 0.5]}}}
    forecasts = {"left": curve, "right": deepcopy(curve)}

    def join():
        return report.traces(
            {"batch": [q]}, {"answers": [truth]}, {"s": {"forecasts": forecasts}}
        )

    assert join()[0]["models"] == {"f": {"x": [0.0, 0.5]}}
    forecasts["right"]["curve"]["targets"]["x"][1] = 1.0
    with pytest.raises(ValueError, match="Different curves"):
        join()
    with pytest.raises(ValueError, match="duplicated"):
        report.traces(
            {"batch": [q, q]}, {"answers": [truth]}, {"s": {"forecasts": forecasts}}
        )


def test_portable_scores_and_archive_reject_inconsistent_files():
    import hashlib
    import io
    import zipfile

    from scripts.joint_construction import bundle

    assert bundle.error({"x": [5, 4, 7]}, {"x": [5, 6, 7]}, {"x": 2.0}) == {"x": 0.5}
    for values in [[0, 4, 7], [5, 4], [5, 4, float("nan")]]:
        with pytest.raises(ValueError):
            bundle.error({"x": [5, 4, 7]}, {"x": values}, {"x": 2.0})
    rec = {"a": 5}
    tag = hashlib.sha256(json.dumps(rec).encode()).hexdigest()
    raw = json.dumps({**rec, "artifact_sha256": tag}).encode()
    assert bundle.unpack_record(raw, tag) == rec
    with pytest.raises(ValueError, match="commitment"):
        bundle.unpack_record(raw.replace(b'"a": 5', b'"a": 4'), tag)
    blob = bundle.pack({"audit.json": raw, "more": b"extra"})
    assert blob == bundle.pack({"more": b"extra", "audit.json": raw})
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(blob)) as original,
        zipfile.ZipFile(out, "w") as modified,
    ):
        for k in original.namelist():
            modified.writestr(k, b"changed" if k == "more" else original.read(k))
    with pytest.raises(ValueError, match="contents changed"):
        bundle.verify(out.getvalue(), tag)
