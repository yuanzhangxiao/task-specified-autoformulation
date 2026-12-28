"""The same reply can be moved between machines without changing its meaning."""

from pathlib import Path

import pytest

from scripts.discovery_llm import collect, dialogue
from scripts.discovery_llm import protocol as p
from tests.test_discovery_llm_collect import response
from tests.test_feedback_paths_campaign import brief


def test_transfer_and_feedback_lineage(tmp_path):
    profile = p.profile("gpt-oss-120b", 2)
    b = brief()
    root = tmp_path / "dialogue"
    session = dialogue.Dialogue(root, profile)
    with pytest.raises(dialogue.Waiting) as pending:
        session.ask(b, 0)
    req = pending.value
    transfer = collect.collect(req.path, req.pin, tmp_path / "worker", send=response)
    session.receive(Path(transfer["path"]), transfer[p.SEAL])
    first = session.ask(b, 0)
    assert len(first) == 4
    session.check()
    next_turn = {"previous": p.digest(session.log), "evidence": {"training_nmse": 1.0}}
    with pytest.raises(dialogue.Waiting) as pending:
        session.ask(b, 1, **next_turn)
    req = pending.value
    turn = collect.collect(req.path, req.pin, tmp_path / "second", send=response)
    session.receive(Path(turn["path"]), turn[p.SEAL])
    assert session.ask(b, 1, **next_turn)[0]["status"] == "parsed"
    session.check()
    restored = dialogue.Dialogue(root, profile, verify=True)
    assert first == restored.ask(b, 0)
    with pytest.raises(ValueError, match="digest"):
        restored.ask(b, 1, **(next_turn | {"previous": p.digest("other")}))
    assert restored.ask(b, 1, **next_turn)[0]["seed"] == 5001
    restored.check()
    assert restored.log == session.log
    with pytest.raises(ValueError, match="digest"):
        dialogue.Dialogue(root, p.profile("gemma-4-31b-it", 2)).ask(b, 0)
    with pytest.raises(ValueError, match="digest"):
        session.receive(Path(turn["path"]), transfer[p.SEAL])


def test_mismatched_transfer_before_optimizer(tmp_path):
    b = brief()
    a = dialogue.Dialogue(tmp_path / "a", p.profile("gpt-oss-120b", 1))
    with pytest.raises(dialogue.Waiting) as pending:
        a.ask(b, 0)
    req = pending.value
    answers = collect.collect(req.path, req.pin, tmp_path / "worker", send=response)
    d = dialogue.Dialogue(tmp_path / "b", p.profile("gpt-oss-120b", 0))
    d.receive(Path(answers["path"]), answers[p.SEAL])
    with pytest.raises(ValueError, match="mismatched"):
        d.ask(b, 0)
    assert not (d.folder / "0" / "responses.json").exists()


def test_unacknowledged_direct_draw_cannot_be_sent_to_another_worker(
    tmp_path, monkeypatch
):
    root = tmp_path / "dialogue"
    b, profile = brief(), p.profile("gpt-oss-120b", 0)
    calls = []

    def interrupt(body):
        calls.append(body["seed"])
        raise KeyboardInterrupt()

    monkeypatch.setattr(collect, "post", interrupt)
    with pytest.raises(KeyboardInterrupt):
        dialogue.Dialogue(root, profile, live=True).ask(b, 0)
    # Switching to staged mode must not emit another invitation.
    with pytest.raises(ValueError, match="Missing completed"):
        dialogue.Dialogue(root, profile).ask(b, 0)
    path = root / "0/plan.json"
    other = collect.collect(
        path, p.read(path)[p.SEAL], tmp_path / "other", send=response
    )
    session = dialogue.Dialogue(root, profile)
    session.receive(Path(other["path"]), other[p.SEAL])
    with pytest.raises(ValueError, match="Missing completed"):
        session.ask(b, 0)
    assert not (root / "0/responses.json").exists()
    with pytest.raises(RuntimeError, match="Delivery unknown"):
        dialogue.Dialogue(root, profile, live=True).ask(b, 0)
    assert calls == [617]


def test_completed_direct_journal_can_resume_offline_before_acceptance(
    tmp_path, monkeypatch
):
    root = tmp_path / "dialogue"
    b, profile = brief(), p.profile("gpt-oss-120b", 0)
    with pytest.raises(dialogue.Waiting) as missing:
        dialogue.Dialogue(root, profile).ask(b, 0)
    plan = missing.value
    result = collect.collect(plan.path, plan.pin, root / "0/worker", send=response)
    monkeypatch.setattr(collect, "post", lambda *_: pytest.fail("reissued draw"))
    resumed = dialogue.Dialogue(root, profile)
    assert len(resumed.ask(b, 0)) == 4
    assert resumed.log[0]["replies"] == result[p.SEAL]
    resumed.check()
