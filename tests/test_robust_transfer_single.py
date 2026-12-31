"""Full synthetic transfer with no external services. Includes reverse-order replay."""

from pathlib import Path

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.protected_functions import single as prev
from scripts.robust_transfer import issue, single, study
from scripts.scratch_transfer import registry
from tests.test_function_revision_exchange import answer
from tests.test_protected_functions_study import protected_fixture as protected_fixture
from tests.test_scratch_transfer_study import study_fixture as study_fixture


@pytest.fixture(scope="module")
def locked(request):
    panel, ref, old, ready, item, future = request.getfixturevalue("protected_fixture")
    root = ref.parent / "robust"
    args = panel, ref, old, root, ready["training"], 1
    result = study.run(*args)
    assert not (root / "training/lock.json").exists()
    assert result["models"] == 18 and result["training"] is None
    assert not (panel / item["schedules"]).exists()
    verified = study.run(*args, verify=True)
    assert result["ready"] == verified["training"]
    assert verified["sha256"] == p.sha(root / "training/lock.json")
    assert study.run(*args, verify=True) == verified
    return panel, ref, old, root, verified, item, future


def test_ledger_matches_upstream_and_preserves_costs(locked):
    from scripts.protected_functions import evidence as prior
    from scripts.robust_transfer import evidence

    panel, ref, old, root, ready, _, _ = locked
    pin = ready["training"]
    prev = p.load(root / "training/lock.json", pin)["prior"]
    source = prior.run(panel, ref, old, prev)["evidence"]
    args = (panel, ref, old, root, pin, source)
    summary = evidence.run(*args)
    assert summary == evidence.run(*args)
    data = ids.read(root / "analysis/training.json", summary["evidence"])
    assert summary["models"] == 18 and summary["interrupted"] == 0
    a = data["cases"]["box"]
    assert a["routed.s0"]["calls"] == a["shield.s0"]["total_calls"]
    assert a["combined.s0"]["added_calls"] == a["compact.s0"]["added_calls"]
    assert a["combined.s0"]["linear_solves"] == a["shield.s0"]["linear_solves"]
    assert a["direct.s0"]["added_starts"] == a["compact.s0"]["added_starts"] == 3
    assert data["physical_extra"]["calls"] <= 8 * 108


def test_issue_after_training_replays_every_prior_model(locked):
    panel, ref, old, root, ready, item, future = locked
    args = panel, ref, old, root, ready["training"], 1
    path = panel / item["schedules"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(future + b" ")
    with pytest.raises(ValueError, match="schedule"):
        issue.run(*args)
    path.write_bytes(future)
    body = issue.run(*args)
    assert body["records"] == 18 and body["lock_sha256"] is None
    assert not (root / "issued/lock.json").exists()
    seal = issue.run(*args, verify=True)
    assert seal["receipt"] == body["receipt"]
    assert seal["lock_sha256"] == p.sha(root / "issued/lock.json")
    with pytest.raises(ValueError):
        issue.run(*args[:4], "a" * 64, 1, verify=True)
    audit = root / "service" / "box" / "combined.s0.json"
    retained = audit.read_bytes()
    try:
        audit.write_bytes(b"{}")
        with pytest.raises(ValueError):
            issue.run(*args, verify=True)
    finally:
        audit.write_bytes(retained)


def test_one_command_agrees_with_panel_and_never_reuses_an_unknown_packet(
    locked, tmp_path
):
    panel, ref, _, root, ready, item, future = locked
    packet, request = registry.public_paths(panel, item)
    home = ref / "fits/box/s0"
    deployed = tmp_path / "active"
    base, lib, prior = home / "frozen", home / "library", tmp_path / "routed"
    lock = p.load(root / "training/lock.json", ready["training"])
    models = lock["jobs"]["box/s0"]["models"]
    setup = packet, request, base, lib, models["library.s0"], prior
    stage = prev.continue_fit(*setup, mode="routed")
    payload = {"first": "T*exp(-T**2)", "second": "bad", "third": "T"}
    response = collect.collect(
        Path(stage["plan"]),
        stage["plan_sha256"],
        tmp_path / "fake",
        send=lambda body: answer(body, payload),
    )
    done = prev.continue_fit(
        *setup, mode="routed", reply=(Path(response["path"]), response[p.SEAL])
    )
    args = packet, request, base, lib, prior, done[ids.DIGEST], deployed
    first = single.continue_fit(*args)
    assert first == single.continue_fit(*args, verify=True)
    assert first["nonlinear"]["starts"] <= 3
    selection = p.load(root / "fits/box/s0/models/combined.json", models["combined.s0"])
    actual = ids.read(deployed / "result.json", first["model"])
    assert actual["selected"]["result"] == selection["selected"]["result"]
    assert actual["selected"]["model"] == selection["selected"]["model"]
    settings = packet, deployed, first["model"]
    batch = p.decode(future)
    pred = single.predict(*settings, batch)
    assert pred == single.predict(*settings, batch, reverse=True)
    with pytest.raises(ValueError):
        single.predict(*settings, batch | {"truth": {}})
    with pytest.raises(ValueError, match="directory"):
        single.continue_fit(*args[:-1], prior / "other")
    with pytest.raises(ValueError):
        single.continue_fit(*args[:-2], "0" * 64, tmp_path / "another")
