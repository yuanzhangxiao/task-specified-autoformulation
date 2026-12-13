"""Exercise directed balances on renamed public training channels."""

import json
from copy import deepcopy

import pytest

from autoformalism.research.common_balance import checks, generate
from autoformalism.research.common_prompt import interpret
from autoformalism.research.trajectory_function_fitting import fit_formula
from scripts.run_automatic_construction import PUBLIC, TASKS, events


@pytest.fixture(scope="module")
def renamed():
    packet = PUBLIC / TASKS["basin"]
    prompt = (packet / "proposer_prompt.txt").read_text()
    rows = events(packet, "train")
    names = {
        "inflow_up": "x_west",
        "inflow_down": "x_east",
        "area_up": "a_west",
        "area_down": "a_east",
        "crest_up": "c_west",
        "crest_down": "c_east",
        "initial_up": "reading_west",
        "h_down": "z_east",
        "warning_depth": "limit",
    }
    for old, new in names.items():
        prompt = prompt.replace(old, new)
    prompt = prompt.replace("upstream", "west").replace("downstream", "east")
    for row in rows:
        for role in ("inputs", "targets", "covariates"):
            row[role] = {names[n]: v for n, v in reversed(row[role].items())}
    contract = interpret(prompt, rows)
    return contract, rows, generate(contract, rows)


def test_bound_roles_survive_renaming_and_fit(renamed):
    contract, rows, pool = renamed
    assert len({p["family"] for p in pool}) == len(pool) == 36
    assert generate(contract, rows) == pool
    scores = [p["evidence"]["balance_rate_rmse"] for p in pool]
    assert scores == sorted(scores)
    top = pool[0]
    assert top["evidence"]["transfer"] == ["z_west", "z_east"]
    assert top["graph"]["initializers"]["z_west"]["channel"] == "reading_west"
    assert "limit" not in json.dumps(top["formula"])
    fit = fit_formula(top["graph"], top["formula"], rows, max_evaluations=10)
    assert fit["status"] == "fitted"
    fitted = {
        "graph": top["graph"],
        "formula": top["formula"] | {"parameters": fit["parameters"]},
    }
    report = checks(contract, rows, fitted)
    assert report["passed"]
    assert set(report["volume_fluxes"]) == {"z_east", "z_west"}
    assert [g["substeps"] for g in report["grids"]] == [2, 4]
    assert all(g["maximum_storage_gain_above_inflow"] <= 1e-8 for g in report["grids"])
    json.dumps([report, pool], allow_nan=False)
    changed = deepcopy(rows)
    changed[0]["targets"]["z_east"][1] += 10
    assert checks(contract, changed, fitted) == report


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("+ abs(gain_z_west)", "- abs(gain_z_west)"),
        ("/ a_east", "/ (2 * a_east)"),
        ("x_east +", "x_east + 1 +"),
        ("z_east - c_east", "z_east + c_east"),
    ],
)
def test_balance_proof_reads_both_equations_not_labels(renamed, old, new):
    contract, rows, pool = renamed
    model = deepcopy(pool[0])
    equations = model["formula"]["equations"]
    assert old in equations["z_east"]
    equations["z_east"] = equations["z_east"].replace(old, new)
    report = checks(contract, rows, model)
    assert not report["passed"] and "volume balance" in report["reasons"][0]


def test_inactive_flows_and_wrong_start_fail(renamed):
    contract, rows, pool = renamed
    for level in ("z_west", "z_east"):
        model = deepcopy(pool[0])
        model["formula"]["parameters"]["gain_" + level] = 0
        assert not checks(contract, rows, model)["passed"]
    model = deepcopy(pool[0])
    model["graph"]["initializers"]["z_west"]["channel"] = "limit"
    assert not checks(contract, rows, model)["passed"]


def test_absent_misbound_and_unsupported_training_inputs(renamed):
    contract, rows, pool = renamed
    assert generate({"balance": None}, rows) == []
    assert not checks({}, rows, pool[0])["passed"]
    wrong = deepcopy(contract)
    wrong["balance"]["source"]["inflow"] = "x_east"
    with pytest.raises(ValueError, match="roles"):
        generate(wrong, rows)
    invalid = deepcopy(rows)
    invalid[0]["covariates"]["a_west"] = 0
    with pytest.raises(ValueError, match="positive"):
        generate(contract, invalid)
    invalid[0]["trajectory_id"] = "val_000"
    with pytest.raises(ValueError, match="train"):
        generate(contract, invalid)
    with pytest.raises(ValueError, match="train"):
        checks(contract, invalid, pool[0])


def test_explicit_evaluation_split_cannot_enter_generation(renamed):
    contract, rows, pool = renamed
    sample = [rows[0] | {"trajectory_id": "val_synthetic"}]
    assert checks(contract, sample, pool[0], split="val")["passed"]
    with pytest.raises(ValueError, match="train"):
        generate(contract, sample)
    with pytest.raises(ValueError, match="val"):
        checks(contract, rows, pool[0], split="val")
    with pytest.raises(ValueError, match="train or val"):
        checks(contract, [], pool[0], split="test")
