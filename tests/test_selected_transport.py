"""Check the two-model trial on small fictitious tasks without model access."""

import json
import subprocess

import pytest

from scripts import run_selected_reader as trial

api = trial.api
worker = trial.worker
PUBLIC = {
    "text": "Record input (Q) and output (R).\nThe output must respond to the input.",
    "channels": {
        "external_inputs": ["Q"],
        "targets": ["R"],
        "auxiliaries": [],
        "fixed_covariates": [],
    },
}


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "prompts.json").write_text(
        json.dumps({"private_name": PUBLIC | {"private": "secret"}})
    )
    monkeypatch.setattr(trial, "sources", lambda path: {"test": path})
    return tmp_path


def _fake(body):
    content = json.loads(body["messages"][1]["content"])
    if "channels" in content:
        obj = {"effects": [{"evidence": "L2", "force": "required"}]}
    elif "text" in content:
        obj = {"extra": [], "scope": ""}
        if "L1" in content["text"]:
            obj["listed"] = {"Q": "input", "R": "output"}
    elif "structure" not in content:
        obj = {"kind": "influence"}
    elif "delay_quote" in str(body["response_format"]):
        obj = {"delay_quote": "", "nonlinear_feedback_quote": ""}
    else:
        obj = {"source": "Q", "target": "R"}
    return {
        "model": body["model"],
        "usage": {"total_tokens": 12},
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(obj)}}],
    }


def test_identical_question_packets_and_no_duplicate_charges(root):
    sent = {}
    for size in trial.SIZES:
        folder, identity, files = trial.prepare(root, size)
        manifest = files["generate.json"]
        assert b"secret" not in manifest and b"private_name" not in manifest
        assert b"labels" not in manifest
        subprocess.run(["bash", "-n", str(folder / "launch.sh")], check=True)
        assert (
            f"tensor-parallel-size {2 if size == '120b' else 1}"
            in files["launch.sh"].decode()
        )
        sent[size] = []

        def send(body, size=size):
            assert body["model"].endswith("-" + size)
            sent[size].append({k: v for k, v in body.items() if k != "model"})
            return _fake(body)

        got = worker.run(folder, identity, send)
        assert trial.freeze(root, size) == got
        assert worker.run(folder, identity, send) == got
        assert len(sent[size]) == 6
        assert got["c000"][1] == {"tokens": 72, "calls": 6, "responded": 6}
        assert got["c000"][0]["relations"]["m1"]["source"] == "Q"
    assert sent["20b"] == sent["120b"]


def test_protect_unconfirmed_slot_and_tampered_receipts(root):
    folder, identity, _ = trial.prepare(root, "120b")

    def crash(body):
        raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        worker.run(folder, identity, crash)
    with pytest.raises(ValueError, match="Missing cached request"):
        worker.run(folder, identity)
    got = worker.run(folder, identity, _fake)
    assert got["c000"][1]["reserved"] == 1
    assert "selection incomplete" in got["c000"][0]["issues"]
    path = folder / "journal.jsonl"
    path.write_bytes(path.read_bytes().replace(b"reserved", b"responded", 1))
    with pytest.raises(ValueError, match="Damaged"):
        worker.run(folder, identity)


@pytest.mark.parametrize("error", ["model", "duplicate", "stop", "unavailable"])
def test_failed_responses_cannot_be_promoted(root, error):
    folder, identity, _ = trial.prepare(root, "20b")

    def send(body):
        result = _fake(body)
        if error == "model":
            result["model"] = "unrequested"
        if error == "duplicate":
            result["choices"][0]["message"]["content"] = '{"effects":[],"effects":[]}'
        if error == "stop":
            result["choices"][0]["finish_reason"] = "length"
        if error == "unavailable":
            raise TimeoutError
        return result

    got = worker.run(folder, identity, send)
    assert got == worker.run(folder, identity)
    assert "selection incomplete" in got["c000"][0]["issues"]
    path = folder / "selected_reader.py"
    path.write_text("# changed")
    with pytest.raises(ValueError, match="inputs changed"):
        worker.run(folder, identity)
