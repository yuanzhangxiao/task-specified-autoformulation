"""Public messages, fixed-budget transport and cached request contracts."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import prompt_20b_transport as api
from scripts.curve_families import grammar, positive, prepare
from scripts.graph_release import locks
from scripts.interaction_evidence import aces, evidence, messages, responses, stage


def example():
    box = positive.make("attenuation")
    return prepare.request(box["case"], box["patterns"]), evidence.describe(
        responses.terminal(box)
    )


def test_matched_evidence_stages_reveal_no_data_labels():
    packet, summary = example()
    copy = deepcopy(packet)
    payloads = {}
    for arm in messages.ARMS:
        v = messages.extend(packet, summary, arm)
        assert v["schema"] == grammar.SCHEMA
        assert "attenuation" not in json.dumps(v)
        assert "train_" not in json.dumps(v)
        assert "0.4 *" not in json.dumps(v)
        body = json.loads(v["messages"][1]["content"])
        assert len(body.pop("available_families")) == 10
        payloads[arm] = body.pop("local_rate_evidence", None)
        assert body == json.loads(packet["messages"][1]["content"])
    assert payloads["catalog"] is None
    assert payloads["scores"] == {k: v for k, v in summary.items() if k != "profiles"}
    assert payloads["surface"] == summary
    assert packet == copy
    with pytest.raises(ValueError, match="Unexpected"):
        messages.extend(packet, summary, "unrecognized")
    summary["profiles"]["two"]["arguments"][0] = "unknown"
    with pytest.raises(ValueError, match="coordinate"):
        messages.extend(packet, summary, "surface")


def test_replay_bound_to_code_inputs_and_remote_intent(tmp_path, monkeypatch):
    packet, summary = example()
    code = {"v": 1}
    pin = locks.pin(tmp_path, {"data": "public"}, code)
    requests = {"e00": messages.extend(packet, summary, "scores")}
    tasks = {"e00": {"label": "e00"}}
    first = stage.pin_batch(tmp_path, pin, tasks, requests)
    assert (
        first
        == stage.read(tmp_path, code)
        == stage.pin_batch(tmp_path, pin, tasks, requests)
    )
    with pytest.raises(ValueError):
        stage.read(tmp_path, {"v": 2})
    with pytest.raises(ValueError, match="Different batch"):
        stage.pin_batch(tmp_path, pin, tasks, {"e00": packet})
    commands = []
    monkeypatch.setattr(
        aces.subprocess, "run", lambda args, check: commands.append(args)
    )
    aces.submit(tmp_path / "20b")
    assert len(commands) == 3
    assert {Path(v).name for v in commands[1] if str(tmp_path) in v} == set(
        api.SOURCES
    ) | {"generate.json"}
    line = commands[-1][-1]
    assert (
        line.index("sha256sum") < line.index("mkdir submission") < line.index("sbatch")
    )
    assert "--exclude=ac042,ac096,ac098" in line
    path = tmp_path / "20b" / "revision_round_provider.py"
    path.write_text("changed")
    with pytest.raises(ValueError):
        aces.submit(tmp_path / "20b")
    assert len(commands) == 3
