"""Shared-drive proposals remain nested, causal and local to the training complement."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from scripts.scalar_recovery_terms import alternatives
from tests.test_candidate_fitting import _case


def _isolated():
    contract, parent, train = _case()
    train[2]["inputs"]["d"] = [1.0] * 4
    return contract, parent, train


def _forecast(spec, train):
    model = solver._Rollout(spec["graph"], spec["formula"], ["y"], 4)
    records = [model.record(r) for r in solver._rows(train, "train")]
    p = [spec["formula"]["parameters"][k] for k in model.parameters]
    return np.concatenate([z for z, _ in model.run(records, p)], axis=1)


def test_every_variant_recovers_parent_and_has_an_active_extension():
    contract, parent, train = _isolated()
    before = deepcopy((contract, parent, train))
    menu = alternatives(contract, parent, train)
    assert [k for k, _ in menu] == [
        "shared-direct",
        "shared-delayed",
        "shared-transient",
        "shared-combined",
    ]
    assert menu == alternatives(contract, parent, train[::-1])
    expected = _forecast(parent, train)
    for _, child in menu:
        drive = child["evidence"]["shared_drive"]
        assert set(drive["center_and_weight"]) == {"u", "d"}
        np.testing.assert_allclose(
            _forecast(child, train), expected, atol=1e-12, rtol=0
        )
        child["formula"]["parameters"]["responseGain0"] = 1
        assert not np.allclose(_forecast(child, train), expected)
        assert alternatives(contract, child, train) == []
    assert (contract, parent, train) == before


def test_no_excitation_or_only_mixed_input_response_abstains():
    assert alternatives(*_case()) == []
    contract, parent, train = _isolated()
    for row in train:
        row["targets"]["y"] = [3] * 4
    assert alternatives(contract, parent, train) == []


@pytest.mark.parametrize(
    "constraints",
    [
        {"forbidden_inputs": ["u"]},
        {"directions": [{"driver": "u", "expected_sign": 1}]},
        {"mode": "transfer"},
        {"balance": True},
        {"targets": ["y", "z"]},
    ],
)
def test_restricted_proposals_abstain(constraints):
    contract, parent, train = _isolated()
    assert alternatives(contract | constraints, parent, train) == []


def test_training_boundary_and_namespace():
    contract, parent, train = _isolated()
    formula = parent["formula"]
    formula["parameters"]["responseGain0"] = formula["parameters"].pop("a")
    formula["equations"]["y"] = "responseGain0*d+b*u+c*v"
    _, child = alternatives(contract, parent, train)[0]
    assert child["formula"]["parameters"]["responseGain0"] == 0.3
    train[-1]["trajectory_id"] = "validation_1"
    with pytest.raises(ValueError, match="unique train"):
        alternatives(contract, parent, train)
