"""Removing mechanism requests is a separate, prompt-only ablation."""

import json
from pathlib import Path

import pytest

from autoformalism.research.formal_task import Task
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import names, names_mode, worker
from tests.test_formal_task import case


def test_only_public_column_headers_reach_remote_and_empty_is_valid(
    tmp_path, monkeypatch
):
    task = Task.model_validate(case())
    roles = names.interface(task.channels)
    assert roles == names.interface(reversed(task.channels))
    packet = names.packet(roles)
    assert json.loads(packet["messages"][1]["content"]) == roles
    assert all(set(seq) <= {c.name for c in task.channels} for seq in roles.values())
    with pytest.raises(ValueError, match="Ambiguous"):
        names.packet({"targets": ["dup"], "auxiliaries": ["dup"]})
    key = worker.digest(packet)
    plan = {
        "model": "oss",
        "revision": worker.MODELS["oss"][1],
        "worker": ids.sha(Path(worker.__file__)),
        "guided_launcher": ids.sha(Path(names_mode.__file__)),
        "packets": {key: packet},
    }
    names.stage(tmp_path, plan)
    names.stage(tmp_path, plan)
    assert b"python3 names_mode.py " in (tmp_path / "run.sh").read_bytes()
    modes = worker.MODES
    monkeypatch.setattr(worker, "MODES", ("guided",))

    def answer(_url, body):
        assert "response_format" in body
        return {
            "model": body["model"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"states":[]}'}}
            ],
            "usage": {},
        }

    worker.run(tmp_path, "http://127.0.0.1:8000", answer)
    monkeypatch.setattr(worker, "MODES", modes)
    refs = {
        key: {"A": {"mechanisms": [{"kind": "path", "source": "u", "target": "y"}]}}
    }
    review = names.audit(tmp_path, plan, refs)
    assert review["requests"] == len(worker.SEEDS)
    assert all(x["status"] == "valid" and not x["all_roles"] for x in review["ledger"])
    with pytest.raises(ValueError, match="Wrong public"):
        names.audit(tmp_path, plan | {"revision": "bad"}, refs)


def test_direction_memory_and_direct_paths_are_different():
    rule = {
        "kind": "delayed_removal",
        "source": "u",
        "stock": "s",
        "measured_rate": "r",
    }
    item = {"driver": "u", "target": "r", "effect": "raises", "path": "latent"}

    def check(entry, requirement=rule):
        return names.verify([entry], {"mechanisms": [requirement]})[0]

    assert check(item)["matched"]
    assert not check(item | {"effect": "lowers"})["matched"]
    direct = item | {"path": "direct"}
    assert check(direct)["signed"] and not check(direct)["matched"]
    assert check(direct, {"kind": "path", "source": "u", "target": "r"})["matched"]
    assert check(
        item | {"target": "s", "effect": "lowers"}, rule | {"measured_rate": None}
    )["matched"]
    with pytest.raises(ValueError, match="obligations"):
        names.verify([], {"mechanisms": []})
