"""Clock, ancestry and portable sketch checks on a synthetic device."""

import shutil

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import batch, graph, plans
from scripts.model_discovery import inputs
from tests.test_discovery_llm_collect import response
from tests.test_model_discovery_inputs import fresh


def setup(tmp_path):
    packet, request, _ = fresh(tmp_path / "temp")
    history, root = tmp_path / "history", tmp_path / "trial"
    key = packet.name
    pp, rr = plans.files(history, key)
    shutil.copytree(packet, pp)
    rr.parent.mkdir(parents=True)
    shutil.copy(request, rr)
    tag = ids.write(
        history / "entry/manifest.json",
        {"cases": {key: {"conditions": {"algorithm": inputs.fingerprint(pp, rr)}}}},
    )[ids.DIGEST]
    lock = ids.write(
        history / "training/lock.json",
        {"manifest": tag, "cases": {"algorithm": {key: "previous"}}},
    )
    return history, root, key, lock[ids.DIGEST]


def test_collection_fit_charge_and_resume(tmp_path, monkeypatch):
    h, d, k, pin = setup(tmp_path)
    monkeypatch.setattr(plans, "HISTORY", pin)
    monkeypatch.setattr(plans, "profiles", lambda: [("gpt-oss-120b", 1)])
    monkeypatch.setattr(collect, "post", response)
    release = plans.register(h, d)
    assert release["tasks"] == 1 and release["requests"] == 4
    sig = release["bundle"]
    assert graph.run(h, d, sig, 1, ready_only=True) == {"ready": 0, "total": 1}
    batch.run(d / "transfers/initial", sig, True)
    checked = graph.run(h, d, sig, 1)
    assert checked == graph.run(h, d, sig, 1, verify=True) == graph.run(h, d, sig, 1)
    name = f"{k}/gpt-oss-120b/s1"
    a = p.load(d / "static/manifest.json", checked[p.SEAL])
    receipt = p.load(d / "static" / name / "done.json", a["records"][name])
    assert receipt["common"] and receipt["cost"]["process_cpu_ns"] > 0
    assert receipt["result"]["sketch_requests"] == 4
    assert receipt["result"]["policy"] == "static"
    with pytest.raises(ValueError):
        graph.run(h, d, "0" * 64, 1)
    (h / "entry/requests/algorithm" / (k + ".json")).write_text("{}")
    with pytest.raises(ValueError):
        graph.run(h, d, sig, 1)


def test_no_silent_partial_or_overspend():
    cost = {
        "process_cpu_ns": 1500 * 10**9,
        "provider_client_cpu_ns": 0,
        "interrupted": False,
    }
    assert graph.common(cost)
    assert not graph.common(cost | {"interrupted": True})
    assert not graph.common(cost | {"provider_client_cpu_ns": 1})
    for label in [
        "../gpt-oss-120b/s0",
        "packet_0123456789abcdef/wrong/s1",
        "packet_0123456789abcdef/gpt-oss-120b/s15",
    ]:
        with pytest.raises(ValueError):
            graph._name(label)
