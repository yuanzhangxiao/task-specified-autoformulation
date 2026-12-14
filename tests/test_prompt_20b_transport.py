"""Offline tests of cached public interpretation and extension calls."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import prompt_20b_transport as api


def packet(text="Public task."):
    return {
        "messages": [{"role": "user", "content": text}],
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "number"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    }


def reply(body, content='{"answer":1}', reason="stop"):
    return {
        "model": body["model"],
        "choices": [{"message": {"content": content}, "finish_reason": reason}],
        "usage": {"total_tokens": 121},
    }


def run(root, send):
    api.worker.transport.run(
        root, "http://127.0.0.1:1234", send, read_manifest=api.worker.load_manifest
    )


def test_standalone_worker_and_frozen_requests(tmp_path):
    calls = {"p00": packet(), "e00": packet("Nominate a new term.")}
    plan = api.prepare(tmp_path, calls)
    assert plan == api.prepare(tmp_path, calls)
    assert api.responses(tmp_path) == {}
    assert api.audit(tmp_path)["p00"]["status"] == "pending"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys, pathlib; sys.path.insert(0, sys.argv[1]); "
            "import revision_round_provider as worker; "
            "worker.load_manifest(pathlib.Path(sys.argv[1]))",
            str(tmp_path),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="Different batch"):
        api.prepare(tmp_path, {"p00": packet("new")})
    plan["requests"]["p00"]["n"] = 2
    plan["sha256"] = api.digest(plan["requests"])
    api.save(tmp_path / "generate.json", plan)
    with pytest.raises(ValueError, match="Sampling"):
        api.worker.load_manifest(tmp_path)


@pytest.mark.parametrize(
    "requests",
    [
        {},
        {"p000": packet()},
        {"../p00": packet()},
        {"p00": packet("")},
        {f"p{i:02d}": packet() for i in range(api.worker.MAX_CALLS + 1)},
    ],
)
def test_refuse_invalid_batch(tmp_path, requests):
    with pytest.raises(ValueError):
        api.prepare(tmp_path, requests)
    assert not (tmp_path / "generate.json").exists()


def test_validate_receipts_and_never_retry_reserved_calls(tmp_path):
    api.prepare(tmp_path, {"p00": packet(), "e01": packet("Other")})

    def interrupt(*_):
        raise RuntimeError("worker crashed")

    with pytest.raises(RuntimeError, match="worker crashed"):
        run(tmp_path, interrupt)
    run(tmp_path, lambda _url, body: reply(body))
    run(tmp_path, lambda *_: pytest.fail("Already called"))
    assert api.responses(tmp_path) == {"p00": {"answer": 1}}
    assert api.audit(tmp_path)["e01"] == {"status": "reserved"}
    assert api.audit(tmp_path)["p00"]["usage"] == {"total_tokens": 121}
    path = tmp_path / "generate-responses/p00.json"
    item = json.loads(path.read_text())
    item["response"]["usage"] = {}
    api.save(path, item)
    with pytest.raises(ValueError, match="Modified"):
        api.responses(tmp_path)
    item["revision"] = "wrong"
    api.save(path, item)
    with pytest.raises(ValueError, match="Wrong receipt"):
        api.audit(tmp_path)


def test_malformed_proposals_cannot_reach_the_constructor(tmp_path):
    bad = [
        '{"answer":1,"answer":2}',
        '{"answer":1e999}',
        "[]",
        '{"answer":"no"}',
        '{"answer":1,"extra":1}',
        "invalid",
    ]
    api.prepare(tmp_path, {f"p{i:02d}": packet(str(i)) for i in range(len(bad) + 2)})

    def send(_url, body):
        i = int(body["messages"][0]["content"])
        if i == len(bad):
            raise TimeoutError("offline timeout")
        if i > len(bad):
            return reply(body, reason="length")
        return reply(body, bad[i])

    run(tmp_path, send)
    assert api.responses(tmp_path) == {}
    assert [r["status"] for r in api.audit(tmp_path).values()] == [
        *(["invalid"] * len(bad)),
        "provider_error",
        "invalid",
    ]
    (tmp_path / "generation_transport.py").write_text("changed")
    with pytest.raises(ValueError, match="Staged file changed"):
        api.responses(tmp_path)


def test_one_remote_submission_even_if_scheduler_ack_is_lost(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    api.prepare(directory, {"p00": packet()})
    group = tmp_path / "scratch"
    sbatch = tmp_path / "sbatch"
    sbatch.write_text("#!/bin/sh\necho called >> scheduler-calls\nexit 0\n")
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(api, "GROUP", str(group))
    real = subprocess.run

    def local(cmd, **kw):
        if cmd[0] == "ssh":
            return real(["bash", "-c", cmd[-1]], **kw)
        assert cmd[0] == "rsync"
        folder = Path(cmd[-1].split(":", 1)[1])
        for p in cmd[4:-1]:
            shutil.copyfile(p, folder / Path(p).name)

    monkeypatch.setattr(api.subprocess, "run", local)
    with pytest.raises(subprocess.CalledProcessError) as err:
        api.remote(directory, "submit")
    assert err.value.returncode == 75
    api.remote(directory, "submit")
    saved = next(group.iterdir())
    assert (saved / "scheduler-calls").read_text() == "called\n"


def test_ordered_schema_guard_preserves_keys_and_detects_reordered_manifest(tmp_path):
    call = packet()
    call["schema"]["properties"]["a"] = {"type": "number"}
    orig = api.prepare(tmp_path / "orig", {"p00": call})
    directory = tmp_path / "ordered"
    ordered = api.prepare(directory, {"e00": call}, keep_order=True)

    def keys(req):
        return list(req["response_format"]["json_schema"]["schema"]["properties"])

    assert keys(orig["requests"]["p00"]) == ["a", "answer"]
    assert keys(ordered["requests"]["e00"]) == ["answer", "a"]
    assert orig["requests"]["p00"] == ordered["requests"]["e00"]
    assert api.prepare(directory, {"e00": call}, keep_order=True) == ordered
    api.save(directory / "generate.json", ordered)  # canonical sorting breaks order
    with pytest.raises(ValueError, match="property order"):
        api.audit(directory)
