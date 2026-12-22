"""Physical calls, cache hits, integrity and missing receipts."""

import json

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import prompt_20b_transport as api
from scripts.coupled_revision import dispatch
from scripts.curve_families import grammar
from scripts.interaction_evidence import stage


def test_duplicate_prompts_share_one_receipt_and_keep_the_original(tmp_path):
    packet = {
        "messages": [{"role": "user", "content": "synthetic"}],
        "schema": grammar.SCHEMA,
    }
    entries = {"e00": packet, "e01": packet}
    logical = stage.pin_batch(
        tmp_path, "pin", {k: {"label": k} for k in entries}, entries
    )
    sealed_write(tmp_path / "prepare.json", {"batch": logical["artifact_sha256"]})
    original = dispatch.compact(tmp_path)
    assert original["aliases"] == {"e00": "e00", "e01": "e00"}
    with pytest.raises(ValueError, match="Incomplete"):
        dispatch.restore(tmp_path)
    actual = tmp_path / "dispatch" / "20b"
    response = {
        "model": api.worker.transport.MODEL,
        "usage": {"total_tokens": 12},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(dict.fromkeys(grammar.SLOTS, "sin(T)"))
                },
            }
        ],
    }
    count = []

    def fake(endpoint, body):
        count.append(body)
        return response

    for _ in range(2):
        api.worker.transport.run(
            actual,
            "http://127.0.0.1:8000",
            fake,
            read_manifest=api.worker.load_manifest,
        )
        dispatch.restore(tmp_path)
    assert len(count) == 1
    receipts = api.responses(tmp_path / "20b")
    assert receipts["e00"] == receipts["e01"]
    p = actual / "generate-responses/e00.json"
    assert "cache" not in json.loads(p.read_text())
    assert not json.loads((tmp_path / "20b/generate-responses/e01.json").read_text())[
        "cache"
    ]["physical_request_charged"]
    data = json.loads(p.read_text())
    data["response"]["usage"]["total_tokens"] = 10
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Modified"):
        dispatch.restore(tmp_path)


def test_quota_recovery_writes_one_intent_and_checks_all_worker_hashes(tmp_path):
    import os
    import subprocess

    from scripts.coupled_revision import local_job

    home = tmp_path / "staging area"
    packet = {
        "messages": [{"role": "user", "content": "synthetic"}],
        "schema": grammar.SCHEMA,
    }
    api.prepare(home, {"e00": packet})
    stub = tmp_path / "sbatch"
    stub.write_text("#!/bin/bash\ncat > captured\nprintf '123\\n'\n")
    stub.chmod(0o700)
    cmd = local_job.command(home, str(home), "synthetic")

    def go():
        return subprocess.run(
            ["bash", "-c", cmd],
            env={"PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]},
            capture_output=True,
        )

    assert go().returncode == 0
    assert (home / "reply").read_text() == "123\n"
    assert "checkpoint" in (home / "captured").read_text()
    subprocess.run(["bash", "-n", home / "captured"], check=True)
    assert go().returncode != 0
    assert (home / "reply").read_text() == "123\n"
