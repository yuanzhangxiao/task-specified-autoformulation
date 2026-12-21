"""Independent response integration, seed matching and blind transfer requests."""

import json

import numpy as np
import pytest

from scripts import prompt_20b_transport as api
from scripts.curve_families import grammar, positive, search, subsets
from scripts.interaction_evidence import stage, transfer


@pytest.mark.parametrize("i", range(transfer.N))
def test_truth_legal_and_matches_numerical_training_rollout(i):
    box = transfer.training(i)
    coords = box["slots"]
    case = box["case"]
    assert tuple(coords) == ("u", "v")
    assert all(a["center"] == 0 and a["scale"] == 1 for a in coords.values())
    text = grammar.bind(
        grammar.compile_shape(transfer.formula(i)),
        3,
        coords["u"]["text"],
        coords["v"]["text"],
    )
    assert text in search.menu(coords, (transfer.formula(i),))
    a, b = subsets.design(
        case["rows"], "y", ("u", "v"), (text,), positive.RATE, box["scale"]
    )
    delta = a @ np.array([0.12, 0.35, -0.31, 0.7]) - b
    assert delta @ delta < 1e-12


def test_seed_pairing_and_blind_manifests(monkeypatch, tmp_path):
    monkeypatch.setattr(transfer, "identity", lambda: {"v": 1})
    generated = []
    real = transfer.simulate

    def observe(i, seed, n):
        generated.append(seed)
        return real(i, seed, n)

    monkeypatch.setattr(transfer, "simulate", observe)
    digests = transfer.freeze(tmp_path)
    assert transfer.freeze(tmp_path) == digests
    assert generated == [transfer.TRAIN] * transfer.N
    seeds = {i: set() for i in range(transfer.N)}
    for j in range(3):
        path = tmp_path / f"round-{j}"
        idx = stage.read(path, transfer.identity())
        assert digests[j] == idx["artifact_sha256"]
        calls = api._load(path / "20b")["requests"]
        assert len(calls) == 24
        for i in seeds:
            a, b = (calls[k] for k in transfer.paired(j, i).values())
            assert a["seed"] == b["seed"]
            seeds[i].add(a["seed"])
            for body in (a, b):
                text = body["messages"][-1]["content"]
                assert transfer.formula(i) not in text
                assert "seed" not in json.loads(text)
                assert "generating" not in text and "case_id" not in text
                assert json.loads(text)["available_sources"] == ["u", "v"]
                assert body["temperature"] == 0.8
            assert idx["tasks"][transfer.paired(j, i)["catalog"]]["case"] == i
    assert all(len(s) == 3 for s in seeds.values())
    with pytest.raises(ValueError):
        transfer.paired(3, 0)
    with pytest.raises(ValueError):
        transfer.formula(-1)
