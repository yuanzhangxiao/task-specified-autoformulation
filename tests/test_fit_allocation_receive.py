"""No shell expansion, unverified journal, duplicate or withheld observation."""

import io
import json
import tarfile

import pytest

from scripts.fit_allocation import panel, receive
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.transfer_hybrid import campaign, draws
from tests.test_transfer_hybrid_nominations import pair


def test_safe_transfer_members(tmp_path):
    f = tmp_path / "audit.tar.gz"

    def pack(extra=None):
        with tarfile.open(f, "w:gz") as archive:
            for name in receive.inventory() + ([extra] if extra else []):
                entry = tarfile.TarInfo(name)
                entry.size = 3
                archive.addfile(entry, io.BytesIO(b"abc"))

    pack()
    assert len(receive.members(f)) == 8
    for extra in ("../escape", "states/states-617/plan.json"):
        pack(extra)
        with pytest.raises(ValueError, match="Unexpected journal"):
            receive.members(f)


def test_rederive_and_resume_without_unpaid_calls(tmp_path):
    study = tmp_path / "study"
    case = next(draws.synthetic(61984))
    design = panel.install(study, [case], 1, {})
    payload = {}
    first = None

    def respond(url, request):
        schema = request["response_format"]["json_schema"]["schema"]
        ans = (
            {"states": [pair()]}
            if "states" in schema["properties"]
            else {"h1": ["abs(X)"]}
        )
        return {
            "model": worker.MODELS["qwen"][0],
            "usage": {"total_tokens": 4, "completion_tokens": 2},
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(ans)}}
            ],
        }

    for stage in ("states", "forms"):
        _, pin, batches, _ = campaign.stage(study, design, first)
        for name in batches:
            path = study / "jobs" / name
            with delivery.use_adapter():
                worker.run(path, "http://127.0.0.1:8181", respond)
            for file in ("plan.json", "calls.jsonl"):
                payload[f"{stage}/{name}/{file}"] = (path / file).read_bytes()
        first = campaign.audit(study, design, first, pin)
    dest = tmp_path / "destination"
    assert panel.install(dest, [case], 1, {}) == design
    result = receive.recover(dest, design, payload)
    assert result["states"]["requests"] == 2
    assert result["forms"]["pin"] == first
    assert receive.recover(dest, design, payload) == result
    payment = "states/states-617/calls.jsonl"
    with pytest.raises(ValueError):
        receive.recover(dest, design, payload | {payment: b""})
    with pytest.raises(ValueError, match="Request mismatch"):
        receive.recover(dest, design, payload | {"forms/forms-617/plan.json": b"{}"})
