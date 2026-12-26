"""Public summaries preserve missing audits, signs and all fallback rows."""

import csv
import io

import pytest

from scripts.feedback_paths import tables


def test_csv_keeps_late_columns_and_escapes_user_provided_text():
    with pytest.raises(ValueError, match="No data"):
        tables.csv_text([])
    t = tables.csv_text([{"a": None}, {"a": "   =1+2", "b": -1.5}])
    assert list(csv.DictReader(io.StringIO(t))) == [
        {"a": "", "b": ""},
        {"a": "'   =1+2", "b": "-1.5"},
    ]


def test_one_hidden_loop_is_distinct_from_long_feedback_and_inhibition():
    stats = tables.graph_facts(
        {
            "latent": ["z1", "z2"],
            "target_driven": ["z1"],
            "hidden_links": [["z1", "z2"]],
            "loops": {
                "y1": [{"path": ["y1", "z1", "y1"], "product": "-"}],
                "y2": [{"path": ["y2", "z1", "z2", "y2"], "product": "-"}],
            },
            "arrows": [
                {"source": "y1", "target": "y2", "active": True, "sign": "-"},
                {"source": "y2", "target": "y1", "active": False, "sign": "-"},
                {"source": "y1", "target": "y1", "active": True, "sign": "-"},
                {"source": "z1", "target": "y2", "active": True, "sign": "-"},
            ],
            "paths": [
                {
                    "from": "u1",
                    "to": "y1",
                    "relay": [["u1", "z1", "y1"]],
                    "bypass": [["u1", "y1"]],
                }
            ],
            "joint_loss": None,
        }
    )
    assert stats["targets_with_negative_feedback_via_one_hidden"] == "y1"
    assert stats["direct_target_inhibitions"] == "y1->y2"
    assert stats["formal_pairs_with_relay"] == "u1->y1"
    assert stats["formal_pairs_with_bypass"] == "u1->y1"
    assert stats["targets_with_tied_removal"] == "unassessed"


def test_reporting_keeps_failed_routes_and_multiple_targets_separate():
    prediction = {
        "fallback": True,
        "origin": "return_to_parent",
        "method": "persistence",
        "scientific_eligible": False,
        "nmse": 2.0,
        "targets": {"v": 3.0, "w": 1.0},
    }
    event = {"id": "sample"} | {
        mode: {"fit": label, "scores": {"H": prediction}}
        for mode, label in [("full", "full"), ("omitted", "A")]
    }
    rows = list(tables.events({"systems": {"drive": {"events": [event]}}}))
    assert len(rows) == 4
    assert {r["fit"] for r in rows} == {"full", "A"}
    assert {r["target_nmse"] for r in rows} == {1.0, 3.0}
    assert all(r["fallback"] and not r["eligible_for_review"] for r in rows)
