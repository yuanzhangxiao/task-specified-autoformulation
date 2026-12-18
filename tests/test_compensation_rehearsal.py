"""No revision without a protected, independently reproducible training result."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_compensation_rehearsal as stage
from scripts import verify_compensation as verify
from tests.test_response_rehearsal import _example


def test_lock_score_resume_and_detect_contamination(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    source, joint, out = (tmp_path / n for n in ("previous", "joint", "paired"))
    stage.study.base.run(joint, tasks=tasks, guarded=True)
    stage.study.run(source, tasks=tasks, reuse=joint, protected=True)
    monkeypatch.setattr(stage, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(
        verify, "revise", lambda *_: pytest.fail("expected single output or abstention")
    )
    lock = stage.run(out, source, joint)
    assert len(lock["choices"]) == 5 and not (out / "evaluation").exists()
    original = stage.scoring._evaluate

    def replay(*args):
        assert sealed_read(out / "locked.json") == lock
        return original(*args)

    monkeypatch.setattr(stage.scoring, "_evaluate", replay)
    result = stage.run(out, source, joint, score=True)
    case = result["cases"][tasks[0]]
    assert case["original"] == case["revised"]
    from scripts.report_compensation import render

    assert "Training" in render(out).read_text().title()
    assert case["original"]["expected"] == 12 and not case["original"]["passed"]
    assert any(r["status"] == "previous abstention" for r in case["folds"].values())
    monkeypatch.setattr(stage, "_decide", lambda *_: pytest.fail("refit"))
    assert stage.run(out, source, joint, score=True) == result
    rows[-1]["targets"]["y"][2] += 0.01
    with pytest.raises(ValueError, match="Training pool"):
        stage.run(out, source, joint, score=True)


def test_cannot_change_parent_or_write_in_source(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        stage.run(tmp_path / "old" / "nested", tmp_path / "old", tmp_path / "a")
    with pytest.raises(ValueError, match="separate"):
        stage.run(tmp_path / "a", tmp_path / "old", tmp_path / "a")


def _success():
    return [
        {
            "report": {},
            "start": i,
            "shot": {"calls": 20},
            "initial": {"p": i},
            "terminal_matches": True,
            "objective": 1.0,
            "training_nmse": 0.5,
            "score": 1.0,
            "collateral": [],
            "violations": [],
        }
        for i in (0, 1)
    ]


@pytest.mark.parametrize(
    "damage", ["objective", "start", "terminal", "violation", "budget"]
)
def test_agreement_cannot_hide_a_failure(damage):
    rows = _success()
    assert verify._agreement(rows)
    if damage == "objective":
        rows[1]["objective"] *= 1.1
    if damage == "start":
        rows[1]["initial"] = rows[0]["initial"]
    if damage == "terminal":
        rows[0]["terminal_matches"] = False
    if damage == "violation":
        rows[0]["violations"].append("lost event")
    if damage == "budget":
        rows[0]["shot"]["calls"] = 501
    assert not verify._agreement(rows)


def test_collateral_or_no_benefit_prevents_promotion():
    arm = {"attempts": _success(), "agreement": True, "best": 0}
    control = deepcopy(arm)
    assert not verify._wins(arm, 2.0, control)
    control["attempts"][0]["score"] = 1.5
    assert verify._wins(arm, 2.0, control)
    assert not verify._wins(arm, 0.99, control)
    arm["attempts"][1]["collateral"] = ["readout"]
    assert not verify._wins(arm, 2.0, control)


def test_replay_cannot_mutate_locked_fit(tmp_path, monkeypatch):
    from tests.test_compensating_paths import _case

    e, ref, curves = _case()
    model = {"contract": {"targets": e.names}, "spec": e.spec, "fit": ref["fit"]}
    prior = deepcopy(model)
    monkeypatch.setattr(stage.study.engine, "_input", lambda *a: ("", e.train, {}))
    monkeypatch.setattr(stage.protected, "_engine", lambda *a: e)
    monkeypatch.setattr(stage, "_references", lambda *a: [ref])
    monkeypatch.setattr(
        stage.protected.forecast, "predict", lambda *a: [r["predicted"] for r in curves]
    )
    monkeypatch.setattr(stage.paths, "identify", lambda *a: {"nomination": None})
    out = stage._decide(
        tmp_path, tmp_path, "demo", {"model": model, "omitted": []}, "pin"
    )
    assert out["status"] == "no supported tradeoff"
    assert model == prior


def test_unexposed_change_blocks_terminal_replay():
    from tests.test_compensating_paths import _case

    e, ref, curves = _case()
    ev = stage.paths.identify(e, ref, curves)
    curves[0]["predicted"]["storage"][1] += 0.5
    trial = verify._inspect(
        e,
        [ref],
        ev,
        {r["trajectory_id"]: r for r in curves},
        {"success": True, "parameters": ref["fit"]["parameters"]},
        0,
    )
    assert trial["violations"] == ["changed an unexposed event"]
    assert not trial["terminal_matches"]
