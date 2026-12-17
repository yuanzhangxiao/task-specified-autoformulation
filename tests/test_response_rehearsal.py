"""Complete training decisions, no leakage, and conditional fit safeguards."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import audit_response_replay as diagnostic
from scripts import report_response_rehearsal as report_html
from scripts import run_response_rehearsal as study
from scripts import score_response_rehearsal as scoring
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run


def _example(tmp_path, monkeypatch, *, rare=False):
    c, s, data = _case()
    rows = [deepcopy(data[i % 3]) | {"trajectory_id": f"train_{i}"} for i in range(12)]
    if rare:
        rows = [deepcopy(data[0]) | {"trajectory_id": f"train_{i}"} for i in range(11)]
        rows.append(data[-1] | {"trajectory_id": "train_11"})
    _panel_run(tmp_path, monkeypatch, c, s, rows)

    def generate(_, train, limit):
        assert len(train) in (9, 12) and limit == 2
        return {
            "candidates": [s],
            "provenance": [{"origin": "fixture", "spec_sha256": study.content_hash(s)}],
        }

    monkeypatch.setattr(study.engine.integrated_roster, "generate", generate)
    monkeypatch.setattr(scoring.review, "audit", lambda *_: {"status": "verified"})
    return ("phase_c_control",), rows


def test_clean_run_reuse_and_rejection_of_changed_choice(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch)
    parent, root, replay = [tmp_path / n for n in ("parent", "fresh", "reused")]
    study.base.run(parent, tasks=tasks)
    fresh = study.run(root, tasks=tasks)
    report = scoring.score(root, tasks=tasks)
    assert report == scoring.score(root, tasks=tasks)
    cv = report["cases"][tasks[0]]["decision"]
    assert cv["passed"] and cv["expected"] == 12
    assert not cv["warnings"]
    assert diagnostic.run(root, None, tasks)["results"] == {}
    assert "12/12" in report_html.render(root).read_text()
    monkeypatch.setattr(
        study.engine.candidate_fitting,
        "fit_candidate",
        lambda *_a, **_k: pytest.fail("refit"),
    )
    assert fresh == study.run(root, tasks=tasks)
    study.run(replay, tasks=tasks, reuse=parent)
    reused = scoring.score(replay, parent, tasks)
    assert cv == reused["cases"][tasks[0]]["decision"]
    with pytest.raises(ValueError, match="immutable"):
        study.run(parent / "nested", tasks=tasks, reuse=parent)
    rows[0]["targets"]["y"][2] += 2
    with pytest.raises(ValueError, match="changed"):
        scoring.score(root, tasks=tasks)
    rows[0]["targets"]["y"][2] -= 2
    path = root / tasks[0] / "full/choice.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        report_html.render(root)
    with pytest.raises(ValueError):
        scoring.score(root, tasks=tasks)


def test_omitting_only_exposure_declines_before_optimization(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    root = tmp_path / "rare"
    study.run(root, tasks=tasks)
    key = next(
        k
        for k, v in study.base.splits([r["trajectory_id"] for r in rows]).items()
        if "train_11" in v
    )
    folder = root / tasks[0] / key
    assert not (folder / "joint").exists()
    assert sealed_read(folder / "coverage.json")["screen"]["blockers"] == {
        "u": "unexcited"
    }
    case = scoring.score(root, tasks=tasks)["cases"][tasks[0]]
    assert not case["decision"]["passed"] and case["decision"]["nmse"] is None
    assert case["folds"][key]["reason"] == "missing schedule evidence"


def test_confirmation_rejects_unsettled_all_parameter_fit(tmp_path, monkeypatch):
    c, s, rows = _case()
    result = study.engine.candidate_fitting.fit_candidate(
        c, s, rows, calls_per_start=90
    )
    arm = {"spec": s, "name": "direct"}
    shot = {"shot": {"parameters": result["fit"]["parameters"]}}
    post = result | {"numerical_agreement": False}
    row = {"id": "test", "admission": ["continue_fit"], "action": "continue_fit"}
    monkeypatch.setattr(study.engine, "_fit", lambda *_: (post, row))
    pair = {"on": "train_2", "off": "train_1", "start": 1, "target": "y"}
    audit, choice = study._confirm(
        tmp_path,
        "pin",
        {"train": rows, "contract": c},
        ((), "p", arm, shot),
        (s, result),
        pair,
    )
    assert not choice and "continue_fit" in audit["reasons"]
    assert audit["trace"]["relative_rmse"] < 1e-6


def test_rank_protected_revisions_only():
    def arm(valid, loss):
        start = {
            "trace": {"relative_rmse": loss},
            "nmse": loss,
            "shot": {"parameters": {}},
        }
        return {"name": "direct", "passed": valid, "starts": [start], "best": 0}

    record = {"p00": {"arms": [arm(False, 0.0)]}}
    assert study._nominate(record) is None
    record["p01"] = {"arms": [arm(True, 0.02), arm(True, 0.01)]}
    assert study._nominate(record)[0][0] == 0.01


def test_cost_of_a_warning_uses_only_affected_events():
    a = {"route": "warning", "status": "forecast", "nmse": 0.02, "misses": []}
    b = a | {"nmse": 0.04, "misses": [{}, {}]}
    c = a | {"route": "original", "nmse": 100}
    text = report_html._cost([a, b, c])
    assert "0.030000 + (1/2)" in text
    assert not report_html._cost([c])
    assert not report_html._cost([a, b | {"status": "failed"}])


def test_rejected_checkpoint_is_held_fixed_during_resolution_probe(monkeypatch):
    class FakeEngine:
        def set_resolution(self, steps):
            self.steps = steps

        def replay(self, point):
            assert point["parameters"] == {"k": -2.0}
            point["replay_reasons"] = (
                ["resolution_unverified"] if self.steps < 8 else []
            )
            if self.steps < 8:
                return None
            return {}, {"nmse": 0.02, "curves": []}

    monkeypatch.setattr(
        diagnostic.trials.fitting,
        "_describe",
        lambda *_: {"grid_gap": 0.002, "reasons": ["contrast"]},
    )
    monkeypatch.setattr(
        diagnostic.trials, "_trace", lambda *_: {"at_peak": 1, "relative_rmse": 1.2}
    )
    attempt = {
        "steps": 4,
        "start": 0,
        "parameters": {"k": -2.0},
        "replay_reasons": ["resolution_unverified"],
    }
    result = diagnostic._inspect(FakeEngine(), {}, attempt)
    assert [a["steps"] for a in result["grids"]] == [4, 8]
    assert result["grids"][-1]["remaining"] == ["contrast"]
    with pytest.raises(ValueError, match="did not reproduce"):
        diagnostic._inspect(FakeEngine(), {}, attempt | {"steps": 8})
