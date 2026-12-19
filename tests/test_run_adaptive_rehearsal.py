"""Exercise both complete procedures with a small invented public task."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_adaptive_rehearsal as panel
from tests.test_protected_response import _restricted
from tests.test_response_rehearsal import _example


def test_final_protected_confirmation_keeps_its_separate_allowance(tmp_path):
    with panel.mode("adaptive"):
        recovery = panel.study.protected_response
        receipt, choice = recovery.confirm(tmp_path, "pin", *_restricted(tmp_path))
    assert receipt["status"] == "protected_agreement"
    assert receipt["search_calls"] == sum(s["calls"] for s in receipt["stages"])
    assert choice["recovered"] and choice["model"]["guarded"]


def test_two_complete_fits_resume_without_rescoring(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    root = tmp_path / "paired"
    decision = panel.run(root, 1, tasks)
    assert decision == panel.verify(root, tasks)
    assert decision["arms"]["control"] != decision["arms"]["adaptive"]
    for arm in panel.ARMS:
        folder = root / arm
        lock = sealed_read(folder / "locked.json")
        assert len(lock["choices"]) == 5
        assert not (folder / "assessment.json").exists()
        blocked = 0
        for label, digest in lock["choices"].items():
            current = folder / label
            timing = sealed_read(current / "timing.json")
            assert timing["choice"] == digest and timing["cpu_seconds"] >= 0
            choice = sealed_read(current / "choice.json")
            if "train_11" in choice["omitted"]:
                assert not (current / "joint").exists()
                assert choice["route"] == "abstain"
                blocked += 1
                continue
            info = sealed_read(current / "joint/plan.json")
            assert not set(info["input"]["events"]) & set(choice["omitted"])
            with panel.mode(arm):
                assert info["policy"] == panel._policy()
        assert blocked == 1
    monkeypatch.setattr(
        panel.study.engine.candidate_fitting,
        "fit_candidate",
        lambda *a, **k: pytest.fail("recomputed fit"),
    )
    assert panel.run(root, 1, tasks) == decision
    rows[0]["targets"]["y"][1] += 1
    with pytest.raises(ValueError, match="implementation changed"):
        panel.verify(root, tasks)


def test_partial_lock_rejected_before_assessment(tmp_path, monkeypatch):
    tasks, _ = _example(tmp_path, monkeypatch)
    root = tmp_path / "example"
    panel.run(root, 1, tasks)
    path = root / "adaptive" / tasks[0] / "full/choice.json"
    path.write_bytes((root / "control" / tasks[0] / "full/choice.json").read_bytes())
    monkeypatch.setattr(panel, "plan", lambda *_: pytest.fail("unchecked release"))
    with pytest.raises(ValueError, match="Unbound forecast"):
        panel.verify(root, tasks)
    (root / "adaptive/locked.json").unlink()
    with pytest.raises(FileNotFoundError):
        panel.verify(root, tasks)


def test_same_budget_and_only_one_changed_setting(monkeypatch):
    control = panel._policy()
    with panel.mode("adaptive"):
        settings = panel._policy()
    assert control == panel._policy()
    assert settings != control
    assert settings["retry_calls_per_start"] == control["retry_calls_per_start"]
    assert settings["calls_per_start"] == control["calls_per_start"]
    wrong = iter([control, settings | {"calls_per_start": 500}])
    monkeypatch.setattr(panel, "_policy", lambda: next(wrong))
    with pytest.raises(ValueError, match="fitting option"):
        panel.plan()
    with pytest.raises(ValueError, match="Unknown fitting arm"):
        panel.mode("legacy")
