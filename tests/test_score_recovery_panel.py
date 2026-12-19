"""Post-lock training-only replay with a synthetic public release."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_response_rehearsal as prior
from scripts import score_recovery_panel as panel
from tests.test_response_rehearsal import _example


@pytest.fixture
def archive(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    monkeypatch.setattr(panel.replay.study, "TASKS", tasks)
    source, root, out = (tmp_path / p for p in ("previous", "new", "scores"))
    old = prior.run(source, tasks=tasks, protected=True)
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "recovery-panel-1",
            "source": old["artifact_sha256"],
            "labels": old["choices"],
        },
    )
    decisions = {}
    for label, digest in old["choices"].items():
        choice = sealed_read(source / label / "choice.json")
        decisions[label] = {
            "plan": plan["artifact_sha256"],
            "source": digest,
            "omitted": choice["omitted"],
            "route": "warning" if choice["model"] else "abstain",
            "model": choice["model"],
        }

    def save():
        hashes = {}
        for k, v in decisions.items():
            path = root / k / "choice.json"
            path.unlink(missing_ok=True)
            hashes[k] = sealed_write(path, v)["artifact_sha256"]
        lock = root / "locked.json"
        lock.unlink(missing_ok=True)
        sealed_write(lock, {"plan": plan["artifact_sha256"], "choices": hashes})

    save()
    return (root, source, out), rows, decisions, save


def test_sealed_warning_scores_and_resume(archive, monkeypatch):
    paths, rows, _, _ = archive
    seen = []
    predict = panel.integrated_forecast.predict

    def observe(m, signals):
        assert all("targets" not in r for r in signals)
        seen.append(m["artifact_sha256"])
        return predict(m, signals)

    monkeypatch.setattr(panel.integrated_forecast, "predict", observe)
    s = panel.score(*paths)
    assert s["training_only"]
    case = s["cases"]["phase_c_control"]
    assert case["arms"]["recovery"]["decision"]["warnings"] == 9
    assert case["arms"]["recovery"]["decision"]["nmse"] is None
    assert case["paired"]["paired"] == 9 and case["paired"]["unchanged"] == 9
    assert len(case["events"]["baseline"]) == 12
    assert s["aggregate"]["arms"]["recovery"]["abstained"] == 3
    assert len(seen) == 18 and not s["aggregate"]["issues"]
    monkeypatch.setattr(
        panel.replay, "_evaluate", lambda *_: pytest.fail("duplicate replay")
    )
    assert panel.score(*paths) == s
    rows[-1]["targets"]["y"][-1] += 0.1
    with pytest.raises(ValueError, match="release"):
        panel.score(*paths)


def test_incomplete_lock_prevents_every_replay(archive, monkeypatch):
    paths, _, decisions, save = archive
    root, source, out = paths
    monkeypatch.setattr(
        panel.replay.study.engine, "_input", lambda *_: pytest.fail("premature read")
    )
    with pytest.raises(ValueError, match="separate"):
        panel.score(root, source, root / "scores")
    (root / "locked.json").unlink()
    with pytest.raises(FileNotFoundError):
        panel.score(*paths)
    d = decisions.pop("phase_c_control/full")
    save()
    with pytest.raises(ValueError, match="locks"):
        panel.score(*paths)
    for update in ({"omitted": ["train_5"]}, {"source": "unbound"}, {"model": None}):
        decisions["phase_c_control/full"] = d | update
        save()
        with pytest.raises(ValueError, match=r"route|choice|omission"):
            panel.score(*paths)
    assert not out.exists()


def test_rescaling_and_guard_changes_cannot_pass(archive, monkeypatch):
    paths, _, decisions, save = archive
    monkeypatch.setattr(
        panel.replay, "_evaluate", lambda *_: pytest.fail("premature replay")
    )
    d = decisions["phase_c_control/full"]
    for bad in ("guarded", "scales"):
        m = deepcopy(d["model"])
        m.pop("artifact_sha256")
        m["guarded"] = bad != "guarded"
        m["fit"]["scales"]["y"] *= 2
        m["artifact_sha256"] = content_hash(m)
        d["model"] = m
        save()
        with pytest.raises(ValueError, match=r"unguarded|scales"):
            panel.score(*paths)


def test_failed_recovery_omission_has_no_fallback(archive, monkeypatch):
    paths, _, _, _ = archive
    original = panel.integrated_forecast.predict
    calls = []

    def fail_once(m, signals):
        calls.append(1)
        if len(calls) == 4:
            raise ValueError("replay failed")
        return original(m, signals)

    monkeypatch.setattr(panel.integrated_forecast, "predict", fail_once)
    s = panel.score(*paths)["aggregate"]
    assert s["arms"]["recovery"]["failed"] == 1
    assert len(s["paired"]["lost"]) == 1
    assert {"rollout_failure", "lost_forecast"} <= set(s["issues"]["phase_c_control"])
    assert len(calls) == 18
