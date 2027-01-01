"""One blind split with mock authorization, tamper and reverse-order checks."""

import hashlib
from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import integrate
from scripts.information_revision import experiment, issuance, single, upstream
from scripts.model_discovery import inputs
from scripts.robust_transfer import backup
from tests.test_scratch_transfer_registry import prepare, write_manifest


def test_registration_and_reverse(tmp_path: Path):
    public = tmp_path / "public"
    item = prepare(public)
    packet, req = public / item["packet"], public / item["request"]
    rows = inputs.load(packet, req).data.rows[:4]
    question = {
        "packet": packet.name,
        "batch": [
            {"slot": str(i), "schedule": integrate.inputs(row)}
            for i, row in enumerate(rows)
        ],
    }
    source = public / item["schedules"]

    raw = p.encode(question)
    item["sha256"]["schedules"] = hashlib.sha256(raw).hexdigest()
    pin = write_manifest(public, item)
    dest = tmp_path / "fit"
    lock = upstream.run(public, pin, dest)
    assert upstream.run(public, pin, dest, verify=True) == lock
    assert not source.exists()
    gate = tmp_path / "gate.json"
    gate.write_bytes(p.encode({"panels": {}}))

    def emit(verify=False):
        return issuance.run(
            public, dest, lock["digest"], gate, p.sha(gate), verify=verify
        )

    with pytest.raises(ValueError, match="released"):
        emit()
    gate.write_bytes(
        p.encode(
            {
                "panels": {
                    "fresh": {
                        "training": {"artifact": lock["digest"], "sha256": lock["raw"]}
                    },
                    "dev": {"training": {"artifact": "0" * 64, "sha256": "1" * 64}},
                }
            }
        )
    )
    source.parent.mkdir(parents=True)
    source.write_text("{}")
    with pytest.raises(ValueError, match="Schedule"):
        emit()
    assert not (dest / "issued/lock.json").exists()
    source.write_bytes(raw)
    original = emit()
    assert not (dest / "issued/lock.json").exists()
    released = emit(True)
    assert released["receipt"] == original["receipt"] and released["records"] == len(
        experiment.ALL
    )
    assert released["lock_sha256"] == p.sha(dest / "issued/lock.json")
    first = p.load(dest / "issued/box/unchanged.s0/forecasts.json")
    other = tmp_path / "standalone"
    result = single.fit(packet, req, other)
    assert single.fit(packet, req, other, verify=True) == result
    outputs = single.predict(packet, req, other, result["pin"], question)["responses"]
    # Whole-record IDs bind the containing study. Compare the actual equations
    # and the issued curves rather than equating different provenance.
    routes = [
        p.load(path / "models/unchanged.json") for path in (dest / "jobs/box/s0", other)
    ]
    assert backup.identity(routes[0]["selected"]) == backup.identity(
        routes[1]["selected"]
    )
    for i, value in outputs.items():
        earlier = first["responses"][i]
        assert earlier["design"] == value["design"]
        for key in ("curve", "issues", "supported"):
            assert earlier["forecast"][key] == value["forecast"][key]
        for route, event in zip(routes, (earlier, value), strict=True):
            assert (
                event["forecast"]["selected"]
                == route["primary"]
                == event["forecast"]["served"]
            )
    with pytest.raises(ValueError, match="digest"):
        single.fit(packet, req, other, early="screen")
    checkpoint = dest / "jobs/box/s0/models/unchanged.json"
    checkpoint.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        emit(True)


def test_unknown_prior(tmp_path):
    base = tmp_path / "public"
    p0 = write_manifest(base, prepare(base))
    with pytest.raises(ValueError, match="Partial"):
        upstream.jobs(base, p0, primary=base)
    with pytest.raises(ValueError, match="Partial"):
        upstream.jobs(base, p0, previous=base)
