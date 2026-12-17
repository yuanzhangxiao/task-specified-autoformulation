"""Training-only checks at the structured specification boundary."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import integrated_specification as guard
from autoformalism.research import prose_reader


def _panel():
    contract = {
        "mode": "system",
        "external_inputs": ["pulse", "other"],
        "targets": ["level", "speed"],
        "auxiliaries": ["temp"],
        "required_inputs": ["other"],
        "initialization_mode": "common_hidden_preparation",
        "directions": [{"source": "pulse", "target": "speed", "sign": "positive"}],
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3],
            "inputs": {"pulse": [0, i, 0, 0], "other": [1, 1, 1, 1]},
            "targets": {"level": [1, 1, 1, 1], "speed": [1, 1, 1 - i, 1 + i]},
            "auxiliaries": {"temp": [5, 6, 6, 7]},
            "covariates": {},
        }
        for i in (0, 1)
    ]
    return contract, rows


def test_a_ban_is_distinct_from_silence_or_a_local_sign(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("Unexpected numerical family search")

    monkeypatch.setattr(guard.blind_pathways, "construct", refuse)
    c, rows = _panel()
    result = guard.assess(c, rows)
    assert result["status"] == "clear"
    assert not result["contract_changed"] and not result["reasons"]
    facts = result["evidence"]["pathways"]["pulse"]
    assert not facts["level"]["excluded"]
    assert set(facts["speed"]["excluded"]) == {
        "independent",
        "current_only",
        "nondecreasing",
        "nonincreasing",
    }
    assert facts["speed"]["scalar_crossing"]
    c["forbidden_inputs"] = ["pulse"]
    before = deepcopy((c, rows))
    result = guard.assess(c, rows)
    assert (c, rows) == before and not result["contract_changed"]
    assert result["status"] == "conflict"
    assert result["reasons"] == ["forbidden_input_response"]
    assert result["evidence"]["forbidden_responses"] == [
        {"input": "pulse", "target": "speed"}
    ]
    assert result == guard.assess(c, rows[::-1])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "reason", ["free", "confounded", "other_input", "different_start"]
)
def test_unsupported_premises_cannot_refute_a_ban(reason):
    c, rows = _panel()
    c["forbidden_inputs"] = ["pulse"]
    if reason == "free":
        c["initialization_mode"] = "free"
    elif reason == "confounded":
        rows[1]["auxiliaries"]["temp"][1] += 1
    elif reason == "other_input":
        rows[1]["inputs"]["other"][1] += 1
    else:
        rows[1]["targets"]["level"][0] += 1
    assert guard.assess(c, rows)["status"] == "unresolved"


def test_matching_prefix_disagreement_challenges_data_or_preparation():
    c, rows = _panel()
    c["forbidden_inputs"] = ["pulse"]
    rows[1]["inputs"]["pulse"] = [0, 0, 0, 1]
    r = guard.assess(c, rows)
    assert r["status"] == "conflict"
    assert r["reasons"] == ["identical_history_conflict"]
    assert not r["evidence"]["forbidden_responses"]
    conflict = r["evidence"]["premise_conflict"]
    assert conflict["events"] == ["train_0", "train_1"]
    assert conflict["time"] == 2 and conflict["target"] == "speed"
    assert conflict["error_bound"] == 0.5 > conflict["tolerance"]
    # Free unobserved preparation can explain even an entire matching schedule.
    rows[1]["inputs"]["pulse"] = [0] * 4
    assert guard.assess(c, rows)["status"] == "conflict"
    c["initialization_mode"] = "free"
    assert guard.assess(c, rows)["status"] == "unresolved"


def test_unforced_identical_starts_can_also_challenge_the_premises():
    c, rows = _panel()
    for row in rows:
        row["inputs"] = {}
    c.update(required_inputs=[], external_inputs=[], directions=[])
    assert guard.assess(c, rows)["reasons"] == ["identical_history_conflict"]


def test_independent_of_experiment_a_role_cannot_be_both_required_and_forbidden():
    c, rows = _panel()
    c["initialization_mode"] = "free"
    c["required_paths"] = [{"source": "pulse", "target": "level"}]
    c["forbidden_inputs"] = ["pulse", "other"]
    result = guard.assess(c, rows)
    assert result["status"] == "conflict"
    assert result["evidence"]["required_and_forbidden"] == ["other", "pulse"]
    assert result["reasons"] == ["conflicting_input_roles"]


def test_isolation_from_public_roles_with_one_area_and_no_matched_pair():
    prompt = """Predict tank level `level_red` from local supply `flow_red`.
A disconnected tank receives `flow_green`. No transfer is allowed.
Model a nonnegative level and threshold outlet. The initial value is available.
Covariates are `area_red` and `threshold_red`."""
    row = {
        "trajectory_id": "train_0",
        "time": [0.0, 2.0, 3.0],
        "targets": {"level_red": [1, 4, 4]},
        "inputs": {"flow_red": [0, 4, 0], "flow_green": [5, 8, 1]},
        "auxiliaries": {},
        "covariates": {"area_red": 2, "threshold_red": 1},
    }
    _, contract = prose_reader.incumbent(prompt, [row])
    result = guard.assess(contract, [row])
    assert result["status"] == "conflict"
    assert result["reasons"] == ["local_storage_ceiling_exceeded"]
    assert result["evidence"]["local_ceiling"]["witnesses"][0]["ceiling"] == 3
    row["targets"]["level_red"][1] = 3
    assert guard.assess(contract, [row])["status"] == "clear"
    other = deepcopy(row)
    other["trajectory_id"] = "train_1"
    other["inputs"]["flow_green"][1] += 1
    other["targets"]["level_red"][1] -= 1
    assert guard.assess(contract, [row, other])["reasons"] == [
        "forbidden_input_response"
    ]


def test_invalid_or_held_out_records_rejected_even_before_a_role_conflict():
    c, rows = _panel()
    for wrong in ("other", ["other", "other"], ["missing"]):
        with pytest.raises(ValueError, match="forbidden_inputs"):
            guard.assess(c | {"forbidden_inputs": wrong}, rows)
    with pytest.raises(ValueError, match="targets"):
        guard.assess(c | {"targets": ["speed"]}, rows)
    with pytest.raises(ValueError, match="required paths"):
        guard.assess(c | {"required_paths": [{}]}, rows)
    for label in ("val_00", "test_00", "train_1"):
        rows[0]["trajectory_id"] = label
        with pytest.raises(ValueError, match="train"):
            guard.assess(c | {"forbidden_inputs": ["other"]}, rows)


def test_endpoint_ban_applies_only_to_that_output_and_keeps_other_obligations():
    c, rows = _panel()
    c["required_inputs"].append("pulse")
    c["forbidden_paths"] = [{"source": "pulse", "target": "level"}]
    assert guard.assess(c, rows)["status"] == "clear"
    c["forbidden_paths"][0]["target"] = "speed"
    assert guard.assess(c, rows)["reasons"] == ["forbidden_input_response"]
    c["required_paths"] = [
        {"source": "pulse", "target": "level"},
        {"source": "level", "target": "speed"},
    ]
    assert guard.assess(c, rows)["reasons"] == ["conflicting_input_roles"]
    c["required_paths"] = []
    c["forbidden_paths"].append({"source": "pulse", "target": "level"})
    assert guard.assess(c, rows)["evidence"]["inconsistent_endpoints"] == ["pulse"]
    c["forbidden_paths"][0]["kind"] = "direct_only"
    with pytest.raises(ValueError, match="forbidden path"):
        guard.assess(c, rows)
