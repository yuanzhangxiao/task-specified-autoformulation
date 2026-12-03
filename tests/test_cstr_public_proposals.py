"""Separation of training events, request reproducibility, and terminal receipts."""

import json

import pytest

from scripts import cstr_public_proposals as study
from scripts import matched_equation_hybrid_provider as provider


def fake_rows():
    return [
        {
            "trajectory_id": name,
            "time": list(range(20)),
            "targets": {"X": [float(i + j) for j in range(20)]},
            "auxiliaries": {"A": [float(i)] * 20},
            "external_inputs": {"B": [2.0] * 20},
        }
        for i, name in enumerate([*study.FITTING_IDS, "train_015", "val_000"])
    ]


@pytest.fixture
def packet(tmp_path, monkeypatch):
    (tmp_path / "proposer_prompt.txt").write_text("Exact public task.")
    monkeypatch.setattr(study, "PUBLIC", tmp_path)
    monkeypatch.setattr(
        study, "read_seal", lambda _p: {"name": "train", "rows": fake_rows()}
    )
    folder = tmp_path / "run"
    return folder, study.prepare(folder)


def test_identical_neutral_prompts_and_held_out_event_boundary(packet):
    root, plan = packet
    calls = plan["requests"]
    human = calls["seed-100"]["messages"][1]["content"]
    assert human.startswith("Exact public task.\n")
    assert "stock" not in human and "train_015" not in human and "val_000" not in human
    for name in study.FITTING_IDS:
        assert name in human
    for body in calls.values():
        assert body["messages"] == calls["seed-100"]["messages"]
    assert study.prepare(root) == plan
    data = json.loads((root / "generate.json").read_text())
    data["requests"]["seed-102"]["messages"][0]["content"] = "changed"
    data["sha256"] = study.digest(data["requests"])
    study.save(root / "generate.json", data)
    with pytest.raises(ValueError, match="copies"):
        study.worker.load_manifest(root)


def test_hard_packet_uses_only_its_public_task_and_training(tmp_path, monkeypatch):
    public = tmp_path / "public"
    hard = public / study.HARD_BENCHMARK
    hard.mkdir(parents=True)
    (hard / "proposer_prompt.txt").write_text("Hard task. Supplied auxiliaries: none.")
    monkeypatch.setattr(study, "PUBLIC", public / study.BENCHMARK)
    reads = []

    def read(path):
        reads.append(path)
        rows = fake_rows()
        for row in rows:
            row["auxiliaries"] = {}
        return {"name": "train", "rows": rows}

    monkeypatch.setattr(study, "read_seal", read)
    root = tmp_path / "run"
    plan = study.prepare(root, "hard")
    assert reads == [hard / "train.json"]
    assert plan["benchmark"] == study.HARD_BENCHMARK
    message = plan["requests"]["seed-100"]["messages"][1]["content"]
    assert message.startswith("Hard task. Supplied auxiliaries: none.")
    assert '["time","X","B"]' in message
    assert "val_000" not in message
    with pytest.raises(ValueError, match="easy or hard"):
        study.prepare(root, "unknown")


def test_receipts_exactly_once_and_parse_failure_is_separate(packet):
    root, _ = packet
    calls = []
    model = {
        k: []
        for k in (
            "differential_equations",
            "algebraic_equations",
            "parameters",
            "target_mappings",
        )
    }
    model["explanation"] = "A test response"

    def fake(_endpoint, req):
        calls.append(req["seed"])
        msg = json.dumps(model) if req["seed"] != 101 else "broken JSON"
        return {
            "choices": [{"message": {"content": msg}}],
            "usage": {"total_tokens": 33},
        }

    for _ in range(2):
        provider.run(
            root,
            "http://127.0.0.1:1234",
            fake,
            read_manifest=study.worker.load_manifest,
        )
    assert calls == list(study.worker.SEEDS)
    result = study.summarize(root)
    assert result["statuses"] == {"responded": 5}
    assert result["rows"][1]["schema_status"] == "failed"
    assert result["rows"][1]["mechanism"] == "needs_review"
    assert result["rows"][0]["schema_status"] == "passed"
    path = root / "generate-responses/seed-100.json"
    item = json.loads(path.read_text())
    item["response"]["usage"] = {}
    study.save(path, item)
    with pytest.raises(ValueError, match="changed"):
        study.summarize(root)


def test_remote_duplicate_and_lost_ack_guards(packet, monkeypatch):
    root, _ = packet
    commands = []
    monkeypatch.setattr(
        study.subprocess, "run", lambda cmd, check: commands.append(cmd)
    )
    study.remote(root, "submit")
    assert "if mkdir submission" in commands[-1][-1]
    assert commands[-1][-1].count("sbatch --parsable") == 1


def test_incomplete_or_unaligned_events():
    rows = fake_rows()
    with pytest.raises(ValueError, match="roster"):
        study.measurements(rows[1:])
    rows[0]["auxiliaries"]["A"].pop()
    with pytest.raises(ValueError, match="synchronized"):
        study.measurements(rows)


def test_remote_shell_ack_and_duplicate_submission(packet, monkeypatch, tmp_path):
    """Run the deployed submission shell against a scheduler that loses its reply."""
    import os
    import shutil
    import subprocess

    root, _ = packet
    group = tmp_path / "scratch"
    exe = tmp_path / "bin"
    exe.mkdir()
    binary = exe / "sbatch"
    binary.write_text("#!/bin/sh\necho called >> scheduler-calls\nexit 0\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(exe) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(study, "GROUP", str(group))
    real = subprocess.run

    def local(cmd, **kw):
        if cmd[0] == "ssh":
            return real(["bash", "-c", cmd[-1]], **kw)
        assert cmd[0] == "rsync"
        folder = cmd[-1].split(":", 1)[1]
        for p in cmd[4:-1]:
            shutil.copyfile(p, str(folder) + "/" + os.path.basename(p))

    monkeypatch.setattr(study.subprocess, "run", local)
    with pytest.raises(subprocess.CalledProcessError) as err:
        study.remote(root, "submit")
    assert err.value.returncode == 75
    study.remote(root, "submit")
    directory = next(group.iterdir())
    assert (directory / "scheduler-calls").read_text() == "called\n"
