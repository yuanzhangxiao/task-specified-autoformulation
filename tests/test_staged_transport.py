"""Offline integrity, resume and standalone tests for the staged reader."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import staged_reader_aces as api

ONE = {
    "data": {
        "channels": {
            "external_inputs": ["a"],
            "targets": ["b"],
            "auxiliaries": [],
            "fixed_covariates": [],
        },
        "lines": {"L1": "Observe a.", "L2": "Model b in response to a."},
    },
    "spans": {"m1": ["L2"]},
}
SOURCE = """
def validate(schema, value):
    if set(value) != {"ok"} or not isinstance(value["ok"],bool):
        raise ValueError("Expected a boolean")

def interpret(item,arm,ask):
    results=[]
    for line in item["data"]["lines"]:
        packet={"messages":[{"role":"user","content":line+str(results)}],
                "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},
                          "additionalProperties":False,"required":["ok"]}}
        results.append(ask("repeat",packet))
        if arm=="whole":
            break
    return {"results":results}
"""


class Reader:
    @staticmethod
    def validate(schema, value):
        if set(value) != {"ok"} or not isinstance(value["ok"], bool):
            raise ValueError("Expected a boolean")

    @staticmethod
    def interpret(item, arm, ask):
        results = []
        for line in item["data"]["lines"]:
            packet = {
                "messages": [{"role": "user", "content": line + str(results)}],
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "additionalProperties": False,
                    "required": ["ok"],
                },
            }
            results.append(ask("repeat", packet))
            if arm == "whole":
                break
        return {"results": results}


def answer(_body, content='{"ok":true}', reason="stop"):
    return {
        "model": api.MODEL,
        "choices": [{"finish_reason": reason, "message": {"content": content}}],
        "usage": {"total_tokens": 12},
    }


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path / "fake_reader.py"
    path.write_text(SOURCE)
    monkeypatch.setattr(api, "LOCAL_READER", path)
    (tmp_path / "public.json").write_text(json.dumps({"x001": ONE}))
    return tmp_path


def test_standalone_paired_worker_and_replay(root):
    identity = api.prepare(root)
    directory = root / "job"
    script = (directory / api.LAUNCHER).read_text()
    assert "--time=00:45:00" in script and "--max-num-seqs 12 " in script
    assert api.MAX_CALLS == 2800
    subprocess.run(["bash", "-n", str(directory / api.LAUNCHER)], check=True)
    runner = """
import json, sys, pathlib
sys.path.insert(0,sys.argv[1])
import revision_round_provider as api
def fake(endpoint,body):
    file = pathlib.Path(sys.argv[1])/'calls.log'
    with file.open('a') as stream:
        print(json.dumps(body), file=stream)
    message = {'content': json.dumps({'ok':True})}
    return {'model':api.MODEL,'choices':[{'message':message,'finish_reason':'stop'}],
            'usage':{'total_tokens':12}}
api._post=fake
api.main()
"""
    for _ in range(2):
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                runner,
                str(directory),
                "generate",
                "http://127.0.0.1:1234",
            ],
            env={**os.environ, "AF_STAGED_ID": identity},
            check=True,
            timeout=30,
        )
    calls = [
        json.loads(line) for line in (directory / "calls.log").read_text().splitlines()
    ]
    assert len(calls) == 3
    assert all(b["seed"] == 100 and b["max_tokens"] == 3584 for b in calls)
    assert any("True" in b["messages"][0]["content"] for b in calls)
    result, usage = api.execute(directory, identity, Reader)
    assert len(result["serial"]["x001"]["results"]) == 2
    assert usage["whole"]["x001"]["tokens"] == 12
    assert usage["serial"]["x001"]["valid"] == 2
    assert identity == api.prepare(root)
    receipt = directory / "receipts" / "serial" / "x001.0001.json"
    record = json.loads(receipt.read_text())
    record["response"]["usage"] = {}
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unexpected call"):
        api.execute(directory, identity, Reader)


def test_interrupted_call_and_provider_error_are_not_reissued(root):
    identity = api.prepare(root)
    calls = []

    def failed(body):
        calls.append(body)
        raise RuntimeError("worker interrupted")

    with pytest.raises(RuntimeError):
        api.execute(root / "job", identity, Reader, failed)
    assert len(calls) == 2

    def timeout(body):
        calls.append(body)
        raise TimeoutError("offline")

    expected = api.execute(root / "job", identity, Reader, timeout)
    assert len(calls) == 3
    assert expected == api.execute(root / "job", identity, Reader)
    assert expected[1]["serial"]["x001"]["reserved"] == 1
    assert expected[1]["serial"]["x001"]["provider_error"] == 1
    assert expected[1]["serial"]["x001"]["invalid"] == 2


@pytest.mark.parametrize(
    "text",
    [
        '{"ok":true,"ok":false}',
        '{"ok":1e999}',
        "[]",
        '{"ok":"true"}',
        '{"ok":true,"extra":2}',
    ],
)
def test_malformed_reply_not_added_to_ledger(root, text):
    reply = answer(None, text)
    assert api._answer(reply, {}, Reader.validate) is None
    assert api._answer(answer(None, reason="length"), {}, Reader.validate) is None


def test_reject_private_data_bad_spans_and_changes_to_the_public_plan(root):
    path = root / "public.json"
    for case in (
        ONE | {"answer": {}},
        ONE | {"spans": {"m1": ["L3"]}},
        ONE | {"data": ONE["data"] | {"private": 0}},
        ONE
        | {
            "data": ONE["data"]
            | {"channels": ONE["data"]["channels"] | {"targets": {"secret": [1, 2]}}}
        },
    ):
        path.write_text(json.dumps({"x001": case}))
        with pytest.raises(ValueError):
            api.prepare(root)
        assert not (root / "job").exists()
    path.write_text(json.dumps({"x001": ONE}))
    identity = api.prepare(root)
    path.write_text(json.dumps({"x001": ONE}, sort_keys=True))
    with pytest.raises(ValueError, match="sealed file"):
        api.prepare(root)
    (root / "job" / api.READER).write_text("# changed")
    with pytest.raises(ValueError, match="differs"):
        api.load_manifest(root / "job", identity)


def test_ambiguous_submission_cannot_spend_twice(root, monkeypatch):
    identity = api.prepare(root)
    group = root / "fake"
    monkeypatch.setattr(api, "GROUP", str(group))
    batch = root / "sbatch"
    batch.write_text('#!/bin/sh\necho "$@" >> registry\nexit 0\n')
    batch.chmod(0o700)
    checksum = root / "sha256sum"
    checksum.write_text("#!/bin/sh\ncat > checksums\n")
    checksum.chmod(0o700)
    monkeypatch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
    actual = subprocess.run

    def local(args, **kwargs):
        if args[0] == "ssh":
            return actual(["bash", "-c", args[-1]], **kwargs)
        assert args[0] == "rsync"
        dest = Path(args[-1].split(":", 1)[1])
        for source in args[4:-1]:
            shutil.copyfile(source, dest / Path(source).name)

    monkeypatch.setattr(subprocess, "run", local)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        api.remote(root, identity, "submit")
    assert exc.value.returncode == 75
    api.remote(root, identity, "submit")
    dest = next(group.iterdir())
    attempts = (dest / "registry").read_text().splitlines()
    assert len(attempts) == 1
    assert "AF_STAGED_ID=" + identity in attempts[0]
    for line in (dest / "checksums").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == digest
