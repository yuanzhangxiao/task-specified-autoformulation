"""A positive requirement and a model using only that source are distinct claims."""

import json
from copy import deepcopy

import pytest

from scripts import check_open_specification as experiment


def test_open_requirement_survives_candidate_rejection(tmp_path):
    x = experiment.run(tmp_path)
    assert x == experiment.run(tmp_path)
    case = x["isolated"]
    assert case["specification_screen"] == "clear"
    # A never changed. The retained public demand is still an assumption.
    assert case["obligations"]["A"]["confidence"] == "unresolved"
    check = case["candidate"]
    assert check["status"] == "conditional_conflict"
    assert check["witnesses"][0]["observations"] == [12, 14]
    assert check["witnesses"][0]["pair_squared_error_lower_bound"] == 2
    assert case["obligations"]["B"]["judgement"] == "omission_identified"
    (new,) = case["added_requirements"]
    assert (new["kind"], new["source"], new["target"]) == ("path", "B", "D")
    assert {e["kind"] for e in case["distinguishing_edits"]} == {
        "add_dependency",
        "via_new_memory",
    }
    assert x["exclusive"]["status"] == "conflict"
    assert x["exclusive"]["evidence"]["forbidden_responses"] == [
        {"input": "B", "target": "D"}
    ]
    path = tmp_path / "open-specification.json"
    path.write_text(json.dumps(x | {"isolated": {}}))
    with pytest.raises(ValueError, match="digest"):
        experiment.run(tmp_path)


def test_covarying_drivers_cannot_be_separated():
    c, rows = experiment.example(covary=True)
    before = deepcopy((c, rows))
    case = experiment.examine(c, rows)
    assert (c, rows) == before
    assert case["candidate"]["status"] == "conditional_conflict"
    assert case["specification_screen"] == "unresolved"
    assert not case["added_requirements"]
    assert {e["source"] for e in case["distinguishing_edits"]} == {"B", "C"}


def test_initial_difference_alone_can_explain_the_whole_record():
    c, rows = experiment.example(unequal_start=True)
    for r in rows:
        d = r["targets"]["D"]
        assert d == [d[0] + t for t in r["time"]]
    case = experiment.examine(c, rows)
    assert case["candidate"]["status"] == "deferred"
    assert not case["added_requirements"] and not case["distinguishing_edits"]


def test_training_only_and_invariant_to_renaming():
    c, rows = experiment.example()
    for row in rows:
        row["inputs"]["flow"] = row["inputs"].pop("B")
    c["external_inputs"] = ["A", "flow", "C"]
    assert experiment.examine(c, rows)["added_requirements"][0]["source"] == "flow"
    with pytest.raises(ValueError, match="open"):
        experiment.examine(c | {"forbidden_inputs": ["flow"]}, rows)
    for extra in ["val_0", "test_0"]:
        with pytest.raises(ValueError, match="train"):
            experiment.examine(c, [rows[0], rows[1] | {"trajectory_id": extra}])
