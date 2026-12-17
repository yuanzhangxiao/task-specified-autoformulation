"""Compact staged-reader continuation preserves every completed answer."""

import json

import pytest

from scripts import recover_staged_reader as recovery
from scripts import staged_reader_aces as gpu


class Demo:
    @staticmethod
    def validate(schema, obj):
        if "flag" not in obj or not isinstance(obj["flag"], bool):
            raise ValueError

    @staticmethod
    def interpret(item, arm, ask):
        packet = {
            "messages": [{"role": "user", "content": arm}],
            "schema": {
                "type": "object",
                "properties": {"flag": {"type": "boolean"}},
                "required": ["flag"],
                "additionalProperties": False,
            },
        }
        return {"out": ask("first", packet)}


def _answer(packet):
    return {
        "model": gpu.MODEL,
        "choices": [
            {"message": {"content": '{"flag": true}'}, "finish_reason": "stop"}
        ],
    }


@pytest.fixture
def interrupted(tmp_path):
    channels = {
        "external_inputs": ["a"],
        "targets": ["b"],
        "auxiliaries": [],
        "fixed_covariates": [],
    }
    item = {
        "data": {
            "lines": {"L1": "The input a affects the output b."},
            "channels": channels,
        },
        "spans": None,
    }
    (tmp_path / "public.json").write_text(json.dumps({"d1": item}))
    identity = gpu.prepare(tmp_path)

    def fail(request):
        if request["messages"][0]["content"] == "serial":
            raise RuntimeError("simulated interruption")
        return _answer(request)

    with pytest.raises(RuntimeError, match="interruption"):
        gpu.execute(tmp_path / "job", identity, Demo, fail)
    return tmp_path


def test_resume_reissues_only_terminal_unconfirmed_slot(interrupted):
    bundle, sha = recovery.prepare(interrupted)
    prior = gpu._parse((bundle / "prior.json").read_bytes())
    assert len(prior["reserved"]) == len(prior["prior"]) == 1
    requests = []

    def respond(request):
        requests.append(request)
        return _answer(request)

    recovery.continue_run(bundle, interrupted / "node", Demo, respond)
    assert requests == [next(iter(prior["reserved"].values()))["input"]["request"]]
    seed = recovery.restore(bundle, interrupted / "local")
    parsed, _ = gpu.execute(interrupted / "local", seed["study"], Demo)
    assert parsed["whole"] == parsed["serial"] == {"d1": {"out": {"flag": True}}}
    assert recovery.prepare(interrupted)[1] == sha
    assert len((bundle / "progress.jsonl").read_text().splitlines()) == 3


def test_tamper_or_duplicate_checkpoint_fails_closed(interrupted):
    bundle, _ = recovery.prepare(interrupted)
    recovery.continue_run(bundle, interrupted / "node", Demo, _answer)
    checkpoint = bundle / "progress.jsonl"
    with checkpoint.open("a") as f:
        f.write(checkpoint.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        recovery.restore(bundle, interrupted / "local")


def test_resume_rejects_an_edited_original(interrupted):
    receipt = next((interrupted / "job/receipts").glob("whole/*.json"))
    row = json.loads(receipt.read_text())
    receipt.write_text(json.dumps(row | {"status": "reserved"}))
    with pytest.raises(ValueError, match="Corrupt"):
        recovery.prepare(interrupted)
