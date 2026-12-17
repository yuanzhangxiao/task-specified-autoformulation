"""Reserve at most one fitting slot and keep independent mechanism checks."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import (
    common_construction,
    prose_reader,
    required_delay_slot,
    transfer_design,
    transfer_panel,
)
from autoformalism.staged_topology import content_hash
from scripts import fitting_intake

EMPTY = {"menu": {}, "counts": {}, "shortlist": []}


@pytest.mark.parametrize("case", transfer_panel.cases())
def test_inserts_one_eligible_slot_within_budget(case):
    contract, train = transfer_panel.train_case(case)
    ordinary = common_construction.generate(contract, train, 3)
    before = content_hash([contract, train, ordinary])
    revised = required_delay_slot.reserve(contract, train, 3, ordinary)
    assert before == content_hash([contract, train, ordinary])
    assert revised == required_delay_slot.generate(contract, train[::-1], 3)
    assert len(revised["shortlist"]) == 3
    assert sum(g.get("selected for fit", 0) for g in revised["counts"].values()) == 3
    assert revised["shortlist"][:2] == ordinary["shortlist"][:2]
    log = revised["reservation"]
    assert log["status"] == "reserved" and log["selected"] == 2
    assert log["displaced"] == content_hash(ordinary["shortlist"][2]["spec"])
    assert not log["support"]["additional_inputs"]
    choice = revised["shortlist"][log["selected"]]
    assert not choice["preflight"]["reasons"]
    spec = choice["spec"]
    (path,) = transfer_design.inventory(
        contract, spec, set(spec["formula"]["parameters"])
    )
    assert path["memory"] == log["paths"][0]["memory"]
    assert path["drivers"] == ["drive"] and log["paths"][0]["private"]
    source = np.concatenate([r["targets"]["source"] for r in train])
    assert path["input_scale"] == pytest.approx(source.mean())
    assert spec["formula"]["initializers"][path["memory"]] == (
        f"(source/{path['input_scale']})"
    )
    second = required_delay_slot.reserve(contract, train, 3, revised)
    assert second["reservation"]["status"] == "already_covered"
    assert second["shortlist"] == revised["shortlist"]


def _additional(c, source, target, kind="path"):
    key = f"requirement_{len(c['requirements'])}"
    c["requirements"].append({"id": key, "text": f"{source} affects {target}"})
    c["required_paths"].append(
        {"requirement_id": key, "source": source, "target": target, "kind": kind}
    )


def test_required_bypass_and_feedback_are_never_removed():
    for a, b in (("receiver", "source"), ("source", "receiver"), ("drive", "receiver")):
        c, train = transfer_panel.train_case("linear")
        _additional(c, a, b)
        bundle = required_delay_slot.reserve(c, train, 2, EMPTY)
        assert bundle["reservation"]["status"] == "unavailable"
        assert bundle["shortlist"] == [] and len(c["required_paths"]) == 3


def test_only_fit_from_admissible_training_information():
    c, train = transfer_panel.train_case("linear")
    ordinary = common_construction.generate(c, train, 2)
    with pytest.raises(ValueError, match="limit"):
        required_delay_slot.reserve(c, train, 1, ordinary)
    with pytest.raises(ValueError, match="train"):
        required_delay_slot.reserve(
            c, [train[0] | {"trajectory_id": "val_a"}], 2, ordinary
        )
    for value in (-1, 0, 4):
        changed = deepcopy(train)
        for event in changed:
            event["targets"]["source"] = [value] * len(event["time"])
        out = required_delay_slot.reserve(c, changed, 2, EMPTY)
        assert out["reservation"]["status"] == "unavailable"
        assert out["reservation"]["attempts"] == []
    c["initialization_mode"] = "common_hidden_preparation"
    (entry,) = required_delay_slot.reserve(c, train, 2, EMPTY)["shortlist"]
    graph = entry["spec"]["graph"]
    (memory,) = set(graph["initializers"]) - set(c["targets"])
    assert graph["initializers"][memory] == {
        "mode": "value",
        "scope": "shared_training",
    }


def test_several_delays_use_their_actual_endpoints_and_keep_all_obligations():
    c, train = transfer_panel.train_case("linear")
    for y, source in (("a", "source"), ("b", "receiver")):
        c["targets"].append(y)
        c["target_domains"][y] = "nonnegative"
        c["units"][y] = "dimensionless"
        for e in train:
            e["targets"][y] = [2 * v for v in e["targets"][source]]
    _additional(c, "drive", "a")
    _additional(c, "a", "b", "delayed_path")
    bundle = required_delay_slot.reserve(c, train, 2, EMPTY)
    assert {a["source"] for a in bundle["reservation"]["attempts"]} == {"source", "a"}
    (entry,) = bundle["shortlist"]
    assert entry["preflight"]["public"]["valid"]
    edges = entry["spec"]["graph"]["sources"]
    for p in c["required_paths"]:
        if p["kind"] == "delayed_path":
            assert any(
                p["source"] in edges[m] for m in edges[p["target"]] if m in edges
            )
    assert len(bundle["reservation"]["paths"]) == 1


def _public(task):
    folder = fitting_intake.public.PUBLIC / fitting_intake.TASKS[task]
    train = fitting_intake.public.events(folder, "train")
    prompt = (folder / "proposer_prompt.txt").read_text()
    return prose_reader.incumbent(prompt, train)[1], train


def test_role_based_candidate_with_and_without_additional_upstream_obligations():
    contract, train = _public("t2-hard")
    (source,) = (
        p["source"] for p in contract["required_paths"] if p["kind"] == "delayed_path"
    )
    for strengthened in (False, True):
        if strengthened:
            for u in contract["external_inputs"]:
                _additional(contract, u, source)
        before = deepcopy(contract)
        bundle = required_delay_slot.reserve(contract, train, 2, EMPTY)
        assert before == contract
        report = bundle["reservation"]
        assert report["status"] == "reserved"
        (path,) = report["paths"]
        assert (
            path["upstream"] == source
            and path["readout"] == contract["removal"]["name"]
        )
        spec = bundle["shortlist"][0]["spec"]
        assert not bundle["shortlist"][0]["preflight"]["reasons"]
        assert set(contract["external_inputs"]) <= set(spec["graph"]["sources"][source])
        if strengthened:
            assert not report["support"]["additional_inputs"]
        else:
            assert report["attempts"][0]["reasons"] == [
                "identical histories preclude the mean objective"
            ]


@pytest.mark.parametrize(
    "task,status", [("t2-easy", "unavailable"), ("cstr-hard", "not_applicable")]
)
def test_unrecognized_diagnostics_keep_the_menu(task, status):
    contract, train = _public(task)
    bundle = required_delay_slot.reserve(contract, train, 1, EMPTY)
    assert bundle["reservation"]["status"] == status
    assert bundle["shortlist"] == []
