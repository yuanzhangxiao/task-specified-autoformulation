"""Staged interpretation is independent of earlier predictions and data values."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import staged_interpretation_20b as stage

TEXT = """The primary objective is to recover the following task-required mechanisms:
- a causal pathway through which x(t) contributes to y(t).
- a delayed regulator-dependent removal pathway associated with r(t).

Target channels:
- y(t): primary nonnegative stored-quantity target
- r(t): regulatory target quantity
Supplied auxiliaries:
- base(t): supplied baseline removal
Declared external inputs:
- x(t): external input
Use these supplied inputs in continuous-time equations.
"""
ROWS = [
    {
        "trajectory_id": "train_003",
        "inputs": {"x": [125.44]},
        "targets": {"y": [30], "r": [22]},
        "auxiliaries": {"base": [3]},
        "covariates": {},
    }
]
PARTS = {
    "policy": {"initialization": "causal", "inputs": {"x": "required"}},
    "m1": {
        "m1": {
            "kind": "path",
            "driver": "x",
            "endpoint": "y",
            "stock": "none",
            "baseline": "none",
        }
    },
    "m2": {
        "m2": {
            "kind": "delayed_removal",
            "driver": "r",
            "endpoint": "latent",
            "stock": "y",
            "baseline": "base",
        }
    },
}


def test_disjoint_replies_context_and_no_injected_answers(monkeypatch):
    def unavailable(*_args):
        pytest.fail("Tried to read prior replies or evaluation spec")

    monkeypatch.setattr(Path, "read_text", unavailable)
    packets = stage.stages(TEXT, ROWS)
    assert set(packets) == set(PARTS)
    for name, packet in packets.items():
        text = packet["messages"][-1]["content"]
        assert json.loads(text)["public_text"] == TEXT
        assert "train_003" not in text and "125.44" not in text
        assert set(packet["schema"]["required"]) == set(PARTS[name])
    merged = stage.combine(TEXT, ROWS, PARTS)
    assert merged == PARTS["policy"] | PARTS["m1"] | PARTS["m2"]
    assert stage.language.compile_reply(TEXT, ROWS, merged)["removal"]
    wrong = deepcopy(PARTS)
    wrong["policy"]["inputs"]["x"] = "forbidden"
    reply = stage.combine(TEXT, ROWS, wrong)
    assert reply["inputs"]["x"] == "forbidden"
    with pytest.raises(ValueError, match="use supplied inputs"):
        stage.language.compile_reply(TEXT, ROWS, reply)


@pytest.mark.parametrize("error", ["missing", "extra", "injected", "swapped"])
def test_reject_malformed_reassembly(error):
    parts = deepcopy(PARTS)
    if error == "missing":
        del parts["policy"]
    elif error == "extra":
        parts["m1"]["inputs"] = {"x": "forbidden"}
    elif error == "injected":
        parts["m1"]["m1"]["driver"] = "x + y"
    else:
        parts["m1"], parts["m2"] = parts["m2"], parts["m1"]
    with pytest.raises(ValueError):
        stage.combine(TEXT, ROWS, parts)


def test_one_target_cannot_occupy_two_distinct_roles():
    data = deepcopy(ROWS)
    del data[0]["targets"]["r"]
    packet = stage.stages(TEXT, data)["m1"]
    roles = packet["schema"]["properties"]["m1"]["properties"]
    assert "delayed_removal" not in roles["kind"]["enum"]
    assert roles["stock"]["enum"] == ["none"]
    data[0]["trajectory_id"] = "test_002"
    with pytest.raises(ValueError, match="training"):
        stage.stages(TEXT, data)


def test_checkpoint_deduplication_and_incomplete_case(tmp_path, monkeypatch):
    source, root = tmp_path / "reference", tmp_path / "staged"
    source.mkdir()
    names = ["one", "two"]
    settings = {
        "abstentions": {
            k: {"prompt": content_hash(TEXT), "training": content_hash(ROWS)}
            for k in names
        },
        "releases": {k: k for k in names},
    }
    plan = sealed_write(source / "plan.json", {"settings": settings})
    sealed_write(source / "frozen.json", {"plan": plan["artifact_sha256"]})
    monkeypatch.setattr(stage, "REFERENCE", source)
    monkeypatch.setattr(stage.base, "PUBLIC", source)
    for name in names:
        (source / name).mkdir()
        (source / name / "proposer_prompt.txt").write_text(TEXT)

    def events(_directory, split):
        assert split == "train"
        return ROWS

    monkeypatch.setattr(stage.base, "events", events)
    index = stage.prepare(root)
    assert index == stage.prepare(root)
    assert index["tasks"]["one"]["stages"] == index["tasks"]["two"]["stages"]
    assert len(stage.transport.audit(root)) == 3
    with pytest.raises(ValueError, match="Incomplete generation"):
        stage.freeze(root)
    labels = index["tasks"]["one"]["stages"]
    monkeypatch.setattr(
        stage.transport,
        "audit",
        lambda _: {
            v: {"status": "invalid" if k == "m2" else "valid"}
            for k, v in labels.items()
        },
    )
    monkeypatch.setattr(
        stage.transport,
        "responses",
        lambda _: {labels[k]: v for k, v in PARTS.items() if k != "m2"},
    )
    record = stage.freeze(root)
    assert record == stage.freeze(root)
    for case in record["tasks"].values():
        assert case["status"] == "invalid"
        assert not case["reply"]
        assert case["parts"]["m1"] == PARTS["m1"]
