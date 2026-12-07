"""Public-only loading, typed initialization and scientific attributions."""

import json
from pathlib import Path

import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.research import freeze_contract as public

PACKETS = Path("artifacts/phase-c-development-final-v2/public")
T2 = PACKETS / "phase_c_dalla_man_t2_canonical_named_easy_rates_v1"
CSTR = (
    PACKETS / "phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1"
)


def test_public_path_language_and_signs_without_dataset_lookup():
    contract = public.load_contract(T2)
    rules = [(r["source"], r["target"], r["kind"]) for r in contract["required_paths"]]
    assert rules == [("meal_rate_g_per_min", "Gp", "path"), ("I", "U", "delayed_path")]
    assert contract["target_domains"] == dict.fromkeys(["Gp", "I", "U"], "nonnegative")
    assert contract["initialization_mode"] == "shared_causal_initialization"
    assert json.loads(json.dumps(contract)) == contract
    cstr = public.load_contract(CSTR)
    assert cstr["target_domains"] == {"T": "positive"}
    assert "reaction heat generation" in cstr["mechanisms"][0]
    assert cstr["initialization_mode"] == "common_hidden_preparation"


def test_refuses_unknown_preparation_and_mismatched_prompt(tmp_path):
    spec = read_seal(CSTR / "specification.json")
    seal(
        tmp_path / "specification.json",
        spec | {"preparation_contract": "use any future point"},
    )
    (tmp_path / "proposer_prompt.txt").write_text(spec["public_prompt"])
    with pytest.raises(ValueError, match="Unsupported"):
        public.load_contract(tmp_path)
    (tmp_path / "proposer_prompt.txt").write_text("modified public text")
    with pytest.raises(ValueError, match="differ"):
        public.load_contract(tmp_path)


def test_refuses_test_and_strips_all_target_histories():
    contract = public.load_contract(T2)
    event = public.load_events(T2, "train", contract)["train_000"]
    inputs = public.forecast_inputs(event, contract)
    assert set(inputs) == {"time", "initial", "supplied"}
    assert inputs["initial"] == {n: v[0] for n, v in event["targets"].items()}
    assert not set(inputs["supplied"]) & set(event["targets"])
    event["targets"] = {k: [v[0], 1e30] for k, v in event["targets"].items()}
    assert public.forecast_inputs(event, contract) == inputs
    with pytest.raises(ValueError, match="partitions"):
        public.load_events(Path("nonexistent"), "test", contract)


@pytest.mark.parametrize("fault", ["grid", "shape", "roles", "partition", "duplicate"])
def test_packet_schema_refuses_malformed_public_data(tmp_path, fault):
    contract = public.load_contract(CSTR)
    row = {
        "targets": {"T": [350, 351]},
        "auxiliaries": {},
        "external_inputs": {n: [2, 3] for n in ("Cf", "Tf", "Tjf")},
        "fixed_covariates": {},
        "time": [2, 3],
        "trajectory_id": "train_000",
    }
    dataset = {"name": "train", "rows": [row]}
    if fault == "grid":
        row["time"] = [2, 2]
    if fault == "shape":
        row["targets"]["T"] = [350]
    if fault == "roles":
        row["auxiliaries"]["Tf"] = row["external_inputs"].pop("Tf")
    if fault == "partition":
        dataset["name"] = "val"
    if fault == "duplicate":
        dataset["rows"].append(row)
    seal(tmp_path / "train.json", dataset)
    with pytest.raises(ValueError):
        public.load_events(tmp_path, "train", contract)


def test_missing_graph_path_has_separate_forecast_closure_and_semantic_status():
    contract = public.load_contract(T2)
    model = {
        "target_kinds": {"Gp": "differential", "I": "differential", "U": "algebraic"},
        "latent_states": ["Z"],
        "rhs_sources": {
            "Gp": ["meal_rate_g_per_min"],
            "I": ["Gp"],
            "Z": ["Z", "I"],
            "U": ["Uii", "Z"],
        },
        "initial_dependencies": {"Z": []},
    }
    complete = public.audit_structure(contract, model)
    assert complete["valid"]
    assert complete["mechanism_status"] == "scientific_attribution_unresolved"
    assert complete["mechanisms"][1]["path_evidence"][0]["witness"] == ["I", "Z", "U"]
    model["rhs_sources"]["U"] = ["Uii", "I"]
    direct = public.audit_structure(contract, model)
    assert direct["graph_valid"] and not direct["valid"]
    assert direct["violations"] == [
        contract["required_paths"][1]["requirement_id"] + ": missing_dynamic_path"
    ]
    model["target_kinds"]["U"] = "differential"
    integrated = public.audit_structure(contract, model)
    assert integrated["valid"]
    assert (
        integrated["mechanisms"][1]["path_evidence"][0]["status"]
        == "target_integrates_driver"
    )
    model["rhs_sources"]["U"] = ["Uii"]
    assert not public.audit_structure(contract, model)["valid"]


def test_feedback_walk_can_carry_memory_even_when_direct_readout_is_algebraic():
    assert public._witness({"U": ["I", "Z"], "Z": ["U"]}, "I", "U", {"Z"}) == [
        "I",
        "U",
        "Z",
        "U",
    ]


def test_ambiguity_does_not_invent_roles_or_assign_negative_domain():
    names = ["seed_timing", "second_seed_timing"]
    desc = dict.fromkeys(names, "seed timing")
    assert public._resolve("seed timing and seed amount", names, desc) is None
    assert public._domain("signed temperature deviation", "K")[0] == "unspecified"


def test_joint_scientific_balance_is_unresolved_and_hidden_initials_checked():
    contract = public.load_contract(CSTR)
    description = {
        "target_kinds": {"T": "differential"},
        "latent_states": ["Z"],
        "rhs_sources": {"T": ["Z", "Tf"], "Z": ["Tjf"]},
        "initial_dependencies": {"T": ["T"], "Z": []},
    }
    audited = public.audit_structure(contract, description)
    assert audited["graph_valid"]
    assert audited["mechanism_status"] == "scientific_attribution_unresolved"
    assert audited["mechanisms"][0]["path_evidence"] == []
    description["initial_dependencies"]["Z"] = ["T"]
    assert (
        "different_hidden_preparation"
        in public.audit_structure(contract, description)["violations"]
    )
    description["initial_dependencies"]["Z"] = ["future"]
    assert (
        "unsupported_initialization"
        in public.audit_structure(contract, description)["violations"]
    )
