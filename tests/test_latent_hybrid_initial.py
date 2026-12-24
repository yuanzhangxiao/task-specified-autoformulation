"""Exercise the early proposal path with unrelated channel names and synthetic data."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import audit, evaluate, initial, issue, screen
from tests.test_latent_hybrid_prompts import packet


def fixture():
    rows = []
    for j in range(4):
        t = np.linspace(0.0, 6.0, 61)
        x = np.sin(t * (1.2 + j)) + 0.1 * j
        y = screen.exposures(x, [{"time": t}], np.array([0.8]))[:, 0]
        rows.append(
            {
                "trajectory_id": f"train_{j}",
                "inputs": {"u": x.tolist()},
                "targets": {"y": (-y).tolist()},
                "auxiliaries": {},
                "covariates": {},
                "time": t.tolist(),
            }
        )
    spec = {
        "graph": {
            "variable_types": {"y": "algebraic"},
            "sources": {"y": []},
            "initializers": {},
        },
        "formula": {
            "equations": {"y": "a"},
            "parameters": {"a": 0.0},
            "initializers": {},
        },
        "evidence": {},
    }
    return spec, rows


def test_partial_projection_and_admission_ignore_symbol_spelling():
    core, rows = fixture()
    offers = initial.rank(core, rows)
    assert offers[0]["link"] == ["u", "y", -1]
    before = deepcopy(core)
    b, h = initial.synthesize(core, offers[0], {"u", "y"})
    assert core == before and b["graph"]["sources"][h] == sorted([h, "u"])
    assert "abs(" in b["formula"]["equations"]["y"]
    assert initial.occupied(b, "y", {"u", "y"}) == {"u"}
    assert not any(r["link"][0] == "u" for r in initial.rank(b, rows))
    with pytest.raises(ValueError):
        initial.synthesize(core, offers[0] | {"link": ["missing", "y", -1]}, {"u", "y"})
    with pytest.raises(ValueError):
        initial.rank(core, [row | {"trajectory_id": "val_000"} for row in rows])
    x = np.column_stack([np.ones(5), np.arange(5), np.arange(5)])
    residual, coeff = initial.partial(x, np.arange(5), x)
    np.testing.assert_allclose(coeff, 0, atol=1e-12)
    np.testing.assert_allclose(residual, 0, atol=1e-12)


def test_algebraic_link_is_occupied_even_with_an_extra_readout():
    spec, _ = fixture()
    g = spec["graph"]
    g["sources"].update({"y": ["r"], "r": ["z", "b"], "z": ["z", "u"]})
    g["variable_types"].update({"r": "algebraic", "z": "differential"})
    assert initial.occupied(spec, "y", {"u", "y", "b"}) == {"u"}
    assert not initial.occupied(spec, "y", {"b", "y"})


def test_separate_controls_distinguish_typography_from_invalid_channels():
    formal = {"mechanisms": [{"kind": "path", "source": "u", "target": "y"}]}
    state = {
        "name": "aux",
        "prediction": "long\u202fresponse",
        "effect": "raises",
        "basis": "hypothesis",
        "driver": "u",
        "target": "y",
    }
    record = {
        "status": "responded",
        "finish": "stop",
        "content": json.dumps({"states": [state]}),
    }
    check = audit.assess(record, packet()["schema"], formal)
    assert not check["strict"]["valid"] and check["spaces"]["endpoints"]
    record["content"] = json.dumps({"states": [state, state | {"target": "missing"}]})
    check = audit.assess(record, packet()["schema"], formal)
    assert not check["spaces"]["valid"] and check["separate"]["count"] == 1
    record["content"] = '{"states":[],"states":[]}'
    assert not audit.assess(record, packet()["schema"], formal)["separate"]["valid"]


def test_reject_undeclared_split_unexecuted_diagnostic_and_reassigned_score(tmp_path):
    with pytest.raises(ValueError):
        issue.packets({}, "unknown")
    assert issue.identified({"id": None}, {}) is None
    with pytest.raises(ValueError):
        issue.identified(
            {"id": "a", "step": 0}, {"fits": {"a": {"checks": [{"executable": False}]}}}
        )
    path = tmp_path / "issued/train/sample"
    path.mkdir(parents=True)
    receipt = ids.write(
        path / "index.json", {"plan": "wrong", "arms": {"frozen": "original"}}
    )
    with pytest.raises(ValueError, match="Unbound"):
        evaluate.read_panel(
            tmp_path, "pin", "sample", "train", "ref", receipt[ids.DIGEST]
        )
