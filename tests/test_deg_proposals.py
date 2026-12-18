"""Separation of paired biological prompts and closed proposal syntax."""

import json

import pytest

from scripts import deg_proposals as spec


def test_paired_packets(tmp_path):
    plan = spec.prepare(tmp_path)
    assert plan == spec.prepare(tmp_path)
    assert len(plan["requests"]) == 24
    for i in range(6):
        a, b = (plan["requests"][f"{arm}{i:02}"] for arm in "pe")
        assert a["seed"] == b["seed"]
        assert json.dumps(b).replace(spec.CUE, "") == json.dumps(a)
    assert "2088.42" in str(spec.packet("C"))
    assert all("2088.42" not in str(spec.packet(arm)) for arm in "ABD")
    with pytest.raises(ValueError, match="incomplete"):
        spec.proposals(tmp_path)


def test_reject_incompatible_and_code(tmp_path):
    def send(url, body):
        props = body["response_format"]["json_schema"]["schema"]["properties"]
        data = {k: v.get("enum", ["short"])[0] for k, v in props.items()}
        if "loss" in data:
            data["loss"] = "detection"
        if "cycle" in data:
            data["cycle"] = "unknown()"
        return {
            "model": body["model"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(data)}}
            ],
        }

    spec.prepare(tmp_path)
    spec.api.worker.transport.run(
        tmp_path,
        "http://127.0.0.1:1234",
        send,
        read_manifest=spec.api.worker.load_manifest,
    )
    result = spec.proposals(tmp_path)
    assert not result["models"]["C"] and not result["models"]["D"]
    assert len(result["models"]["A"]) == 6
    assert "prediction" not in str(result["models"])
