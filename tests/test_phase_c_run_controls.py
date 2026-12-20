"""Controlled misreadings are distinct from ground truth annotations."""

from copy import deepcopy

import pytest

from scripts.graph_release import contrasts
from scripts.phase_c_run import controls
from tests.test_graph_release_contrasts import _events
from tests.test_phase_c_run_cohort import packet


def witness(rows):
    return [w.report() for w in contrasts.bounded(rows, {"y": 0.0})]


def test_rule_uses_equal_prefix_and_strict_bound():
    rows = _events()
    for j, row in enumerate(rows):
        row["inputs"]["exterior"] = [0, 0, 0, j]
    evidence = witness(rows)
    changes = controls.interpret("u", evidence, {"y": 0.999})["translations"]
    assert {k: d["judgement"] for k, d in changes.items()} == {
        "require_response": "required_effect_supported",
        "unspecified": "omission_identified",
        "forbid_response": "contradicted",
        "current_only": "contradicted",
        "current_or_history": "one_reading_survives",
    }
    assert changes["current_or_history"]["proposal"] == [["history_matters"]]
    for i in [
        controls.interpret("u", evidence, {"y": 1.0}),
        controls.interpret("u", evidence, {"y": 0.0}, initialization="separate"),
        controls.interpret("exterior", evidence, {"y": 0.0}),
    ]:
        assert all(t["judgement"] == "unresolved" for t in i["translations"].values())
    with pytest.raises(ValueError):
        controls.interpret("u", evidence, {"y": -1.0})


def test_confounded_and_same_source_inconsistency():
    rows = _events()
    for r in rows:
        r["auxiliaries"] = {"mix": list(r["inputs"]["u"])}
    assert not controls.interpret("u", witness(rows), {"y": 0})["witness"]["excluded"]
    rows = _events()
    more = deepcopy(rows[0])
    more["trajectory_id"] = "train_998"
    more["targets"]["y"][1] = 1.0
    d = controls.interpret("u", witness([*rows, more]), {"y": 0})
    assert d["witness"]["conflict"]
    assert {p["action"] for p in d["translations"].values()} == {
        "review_preparation_or_data"
    }


def test_aggregate_resume(tmp_path):
    root = tmp_path / "controls"
    p = packet(tmp_path / "system")
    first = controls.run(root, [p])
    assert first == controls.run(root, [p])
    assert len(first["summary"]) == 4
    for stat in first["summary"].values():
        assert len(stat["decisions"]) == 5
        assert all(
            sum(c.values()) == stat["inputs"] for c in stat["decisions"].values()
        )
    assert (root / "TRANSLATIONS.csv").is_file()
