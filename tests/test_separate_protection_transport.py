"""End-to-end custody without any real packets or external model calls."""

from copy import deepcopy
from shutil import copytree

import pytest

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import study
from scripts.model_discovery.inputs import load
from scripts.separate_protection import method, panel, policy, release, single
from tests.test_scratch_transfer_registry import prepare, write_manifest
from tests.test_separate_protection_admission import known


def test_confirm_rejects_any_swapped_winner_or_changed_attempt(tmp_path):
    problem, before, _ = known()
    routes, info = policy.apply(problem, before, tmp_path, "test")
    case = {
        "models": {
            key: study.save_model(tmp_path, key, data, False)
            for key, data in routes.items()
        },
        "completion": info,
    }
    release.confirm(tmp_path, case, tmp_path, "test")
    with pytest.raises(ValueError):
        release.confirm(tmp_path, case, tmp_path, "other")
    arm = next(k for k, v in info["winners"].items() if v is not None)
    altered = deepcopy(case)
    altered["completion"]["winners"][arm] = None
    with pytest.raises(ValueError):
        release.confirm(tmp_path, altered, tmp_path, "test")
    altered = deepcopy(case)
    altered["completion"]["attempts"]["levels"]["work"]["calls"] += 1
    with pytest.raises(ValueError):
        release.confirm(tmp_path, altered, tmp_path, "test")


def test_single_training_and_schedules_only(tmp_path):
    data = tmp_path / "inputs"
    item = prepare(data)
    packet, request = (data / item[k] for k in ("packet", "request"))
    root = tmp_path / "experiment"
    result = single.fit(packet, request, root)
    assert result == single.fit(packet, request, root, verify=True)
    assert result["physical_identity"] == "unestablished"
    question = {
        "packet": packet.name,
        "batch": [
            {"slot": "1", "schedule": inputs(load(packet, request).data.rows[0])}
        ],
    }
    args = packet, request, root, result["pin"]
    forecast = single.predict(*args, question)
    assert forecast == single.predict(*args, question, reverse=True)
    assert set(forecast["responses"]) == {"1"}
    with pytest.raises(ValueError):
        single.predict(*args, question | {"outcomes": []})
    with pytest.raises(ValueError):
        single.predict(packet, request, root, "a" * 64, question)
    with pytest.raises(ValueError):
        panel.run(data, "unknown", root, prior=root)
    with pytest.raises(ValueError):
        panel.run(data, "unknown", data)


def test_training_then_separate_identical_and_distinct_manifests(tmp_path):
    peer, public, root = (tmp_path / k for k in ("custody", "original", "run"))
    tag = "novel"
    item = prepare(public)
    packet, request = (public / item[k] for k in ("packet", "request"))
    events = load(packet, request).data.rows
    q = {
        "packet": packet.name,
        "batch": [
            {"slot": str(i), "schedule": inputs(r)} for i, r in enumerate(events[:4])
        ],
    }
    item["sha256"]["schedules"] = p.digest(q)
    pin = write_manifest(public, item)
    job = public, pin, root / tag
    trial = panel.run(*job)
    check = panel.run(*job, verify=True)
    assert check == trial | {"reverse": True}
    assert not peer.exists() and not (public / "held").exists()
    for op, result in (("fit", trial), ("replay", check)):
        (root / f"{tag}-{op}.json").write_bytes(p.encode(result))
    train = release.training(root, tag)
    assert train == release.training(root, tag, verify=True)
    code = method.version()
    study_spec = release.STUDIES[tag]
    section = {
        "manifest": pin,
        "arms": panel.labels([0]),
        "training": {k: trial[k] for k in ("artifact", "sha256")},
        "batches": {},
    }
    for i, batch in enumerate(study_spec["batches"]):
        directory = peer / tag / batch
        copytree(public, directory)
        body = deepcopy(q)
        if i:
            body["batch"].reverse()
        output = directory / item["schedules"]
        output.parent.mkdir(parents=True)
        output.write_bytes(p.encode(body))
        item["sha256"]["schedules"] = p.sha(output)
        manifest = write_manifest(directory, item)
        assert (manifest == pin) == (i == 0)
        section["batches"][batch] = {
            "manifest": manifest,
            "records": {
                "box": {
                    "questions": p.digest(body),
                    "designs": {
                        v["slot"]: p.digest(v["schedule"]) for v in body["batch"]
                    },
                }
            },
        }
    reg = {
        "panels": {tag: section},
        "phase": "schedules",
        "method": p.digest(code),
        "protocol": code["protocol"]["PLAN"],
        **{k: study_spec[k] for k in ("precommit", "design", "registration")},
    }
    path = peer / "schedules-release.json"
    path.write_bytes(p.encode(reg | {"design": "other"}))
    with pytest.raises(ValueError):
        release.forecasts(root, peer, p.sha(path), tag)
    path.write_bytes(p.encode(reg))
    sha = p.sha(path)
    response = release.forecasts(root, peer, sha, tag)
    assert response == release.forecasts(root, peer, sha, tag)
    for batch in study_spec["batches"]:
        lock = p.read(root / tag / batch / "issued/lock.json")
        assert len(lock["records"]) == len(policy.ARMS) == 6
    output.write_bytes(b"{}")
    with pytest.raises(ValueError):
        release.forecasts(root, peer, sha, tag)
