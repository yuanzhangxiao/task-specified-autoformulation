"""Exercise the archive-free command using only an invented driven oscillator."""

import json
from dataclasses import asdict

import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.flow_verifier import engine, public
from scripts.independent_verifier import training
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def example(root):
    rows, model = oscillator()
    task = B.task.model_dump(mode="json")
    noise = law() | {"target_sd": {"position": 0.02}}
    train = [
        {
            "external_inputs": r["inputs"],
            "fixed_covariates": r["covariates"],
            **{k: r[k] for k in ("trajectory_id", "time", "auxiliaries", "targets")},
        }
        for r in rows
    ]
    split = {"name": "train", "rows": train, "fingerprint": content_sha256(train)}
    packet = root / ("packet_" + content_sha256([B.text, task, noise, split])[:16])
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text(B.text)
    for k, obj in [("observation", noise), ("task", task), ("train", split)]:
        seal(packet / (k + ".json"), obj)
    t = training.Training.prepare(B, rows)
    f = {"option": {"model": asdict(model)}, "result": training.sparse_fit(t, model, 0)}
    limit = {
        "feature": "peak",
        "lower": 100,
        "upper": 200,
        "role": "optional",
        "target": "y1",
    }
    obj = {
        "version": 1,
        "packet": packet.name,
        "reading": reading("path"),
        "limits": [limit],
        "trials": {"alpha": public.fitted(f)},
    }
    path = root / "request.json"
    path.write_text(json.dumps(obj))
    return packet, path, root / "answer"


def test_replay_without_a_campaign(tmp_path, monkeypatch):
    args = example(tmp_path)
    with pytest.raises(ValueError, match="No existing"):
        public.assess(*args, verify=True)
    out = public.assess(*args)
    assert out["selection"]["scientific"]["key"] == "alpha"
    assert out["models"]["alpha"]["optional"][0]["status"] == "conflict"
    assert public.assess(*args, verify=True) == out
    monkeypatch.setattr(
        engine, "assess", lambda *a, **kw: pytest.fail("reran a completed request")
    )
    assert public.assess(*args) == out
    packet, request, _ = args
    changed = json.loads(request.read_text())
    changed["limits"][0]["role"] = "required"
    request.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="differs"):
        public.assess(*args)
    with pytest.raises(ValueError, match="outside"):
        public.assess(packet, request, packet / "x")
    assert not (packet / "x").exists()


def test_public_only_and_unambiguous(tmp_path):
    args = example(tmp_path)
    packet, request, dest = args
    raw = request.read_text()
    for change in (
        {"test": []},
        {"packet": "different"},
        {"version": True},
        {"trials": {}},
    ):
        request.write_text(json.dumps(json.loads(raw) | change))
        with pytest.raises(ValueError):
            public.assess(*args)
    for change in (
        {"grade": "supported"},
        {"loss": True},
        {"theta": [None]},
        {"issues": ["ineligible"]},
    ):
        obj = json.loads(raw)
        obj["trials"]["alpha"]["result"].update(change)
        request.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            public.assess(*args)
    request.write_text('{"packet":"fake",' + raw[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        public.assess(*args)
    assert not dest.exists()
    request.write_text(raw)
    (packet / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="public packet"):
        public.assess(*args)
    assert not dest.exists()
