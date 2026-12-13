"""Protect single-store balances from leakage of disconnected forcing."""

from copy import deepcopy

import pytest

from autoformalism.research import common_admission as gates
from autoformalism.research import isolated_store
from autoformalism.research.trajectory_function_fitting import fit_formula
from scripts.run_automatic_construction import PUBLIC, events


@pytest.fixture
def local():
    """Change all names, retaining one measured level and its public geometry."""
    packet = next(PUBLIC.glob("*detention_independent_noise0*"))
    rows = events(packet, "train")
    names = {
        "area_down": "survey",
        "crest_down": "rim",
        "h_down": "depth",
        "inflow_down": "rain",
        "inflow_up": "elsewhere",
    }
    for row in rows:
        for key in ("targets", "inputs", "covariates"):
            row[key] = {names.get(n, n): v for n, v in row[key].items()}
    contract = {
        "mode": "isolated",
        "isolated_store": {
            "level": "depth",
            "initial": "depth",
            "area": "survey",
            "inflow": "rain",
            "threshold": "rim",
        },
        "targets": ["depth"],
        "target_domains": {"depth": "nonnegative"},
        "required_inputs": ["rain"],
        "balance": None,
    }
    return contract, rows


def test_independent_fit_has_no_shared_route(local):
    contract, rows = local
    pool = isolated_store.generate(contract, rows, 24)
    assert len(pool["shortlist"]) == 6
    rates = []
    for entry in pool["shortlist"]:
        assert not entry["preflight"]["reasons"]
        spec = entry["spec"]
        assert spec["graph"]["sources"]["depth"] == ["depth", "rain", "rim", "survey"]
        rates.append(spec["evidence"]["balance_rate_rmse"])
        fit = fit_formula(spec["graph"], spec["formula"], rows, max_evaluations=10)
        assert fit["status"] == "fitted"
        assert isolated_store.checks(contract, spec, fit, rows) == []
        replay = gates.replay(spec, fit, rows, "train", contract)
        audit = gates.finalize(spec, fit, contract, rows, replay)
        assert not audit["reasons"]
    assert rates == sorted(rates)
    changed = deepcopy(rows)
    for row in changed:
        row["inputs"]["elsewhere"] = [33.0] * len(row["time"])
    assert isolated_store.generate(contract, changed[::-1], 24) == pool


def test_changed_balance_or_dependencies_fail(local):
    contract, rows = local
    pool = isolated_store.generate(contract, rows, 1)
    assert len(pool["shortlist"]) == 1
    spec = pool["shortlist"][0]["spec"]
    assert isolated_store.checks(contract, spec, None, rows) == []
    for old, replacement in (("rain -", "rain +"), ("/ survey", "/(2*survey)")):
        changed = deepcopy(spec)
        equations = changed["formula"]["equations"]
        assert old in equations["depth"]
        equations["depth"] = equations["depth"].replace(old, replacement)
        assert isolated_store.checks(contract, changed, None, rows)
    changed = deepcopy(spec)
    changed["graph"]["sources"]["depth"].append("elsewhere")
    assert isolated_store.checks(contract, changed, None, rows)
    inactive = {"parameters": spec["formula"]["parameters"] | {"gain_depth": 0}}
    assert isolated_store.checks(contract, spec, inactive, rows)


def test_contract_split_and_unexcited_history(local):
    contract, rows = local
    spec = isolated_store.generate(contract, rows, 1)["shortlist"][0]["spec"]
    evaluation = [rows[0] | {"trajectory_id": "val_synthetic"}]
    assert isolated_store.checks(contract, spec, None, evaluation, "val") == []
    with pytest.raises(ValueError, match="train"):
        isolated_store.generate(contract, evaluation, 24)
    with pytest.raises(ValueError, match="train or val"):
        isolated_store.checks(contract, spec, None, rows, "test")
    with pytest.raises(ValueError, match="roles"):
        isolated_store.generate(contract | {"required_inputs": ["elsewhere"]}, rows, 1)
    with pytest.raises(ValueError, match="positive"):
        isolated_store.generate(contract, rows, 0)
    for row in rows:
        row["targets"]["depth"] = [0.0] * len(row["time"])
    assert isolated_store.generate(contract, rows, 24)["shortlist"] == []
    rows[-1]["covariates"]["survey"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        isolated_store.generate(contract, rows, 1)
