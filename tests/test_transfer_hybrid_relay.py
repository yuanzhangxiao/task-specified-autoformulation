import json
import subprocess
import sys

import pytest

from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.transfer_hybrid import campaign, dependency, relay
from tests.test_transfer_hybrid_nominations import pair, public, reply


def test_end_to_end_dependent_packet_is_identical(tmp_path):
    tasks = {"demo": public()[1]}
    before = campaign.generate(tasks)[0]["states-617"]
    state = tmp_path / "states" / "states-617"
    delivery.stage(state, before)
    root = tmp_path / "forms" / "forms-617"
    root.mkdir(parents=True)
    for key, value in dependency.bundle("states-617", before).items():
        (root / key).write_bytes(value)
    rec = [pair(), pair() | {"driver": "x1", "name": "<ignore>"}]

    def send(_url, _body):
        return {
            "model": worker.MODELS["qwen"][0],
            "usage": {"total_tokens": 1},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"states": rec})},
                }
            ],
        }

    with delivery.use_adapter():
        worker.run(state, "http://127.0.0.1:8181", send)
    expected, _ = campaign.generate(
        tasks, {"demo-" + s: {"states": rec} for s in ("617", "829")}
    )
    for _ in range(2):
        subprocess.run(
            [sys.executable, "-B", "relay.py", str(root)], cwd=root, check=True
        )
        assert json.loads((root / "plan.json").read_bytes()) == expected["forms-617"]
        assert b"<ignore>" not in (root / "plan.json").read_bytes()
    with pytest.raises(ValueError):
        relay.build(worker, None, before, None, {"prior": "other"})


def test_relay_rejects_untrusted_fields():
    data = campaign.generate({"probe": public()[1]})[0]["states-829"]
    spec = data["rows"][0][1]["response_format"]["json_schema"]["schema"]
    for v in [
        {"driver": "suffix"},
        {"name": "\n"},
        {"mode": "linear"},
        {"extra": 1},
        {"driver": [1]},
        {"hypothesis": None},
    ]:
        assert not relay.extract(reply({"states": [pair() | v]}), spec)
    assert not relay.extract({"content": "{", "finish": "stop"}, spec)
    assert len(relay.extract(reply({"states": [pair(), pair()]}), spec)) == 1
