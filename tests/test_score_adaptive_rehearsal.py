"""The adaptive fitter cannot choose or revise after opening omitted outcomes."""

from copy import deepcopy

import pytest

from scripts import score_adaptive_rehearsal as panel
from tests.test_report_revision_comparison import _case
from tests.test_response_rehearsal import _example


def test_replay_both_complete_policies_resume_and_timing(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    root, out = tmp_path / "train", tmp_path / "scores"
    panel.runner.run(root, 1, tasks)
    reviews = []

    def verify(_src, _c, _spec, _fit, train):
        reviews.append(len(train))
        return {"status": "verified"}

    monkeypatch.setattr(panel.replay.review, "audit", verify)
    monkeypatch.setattr(
        panel.study.engine.candidate_fitting,
        "fit_candidate",
        lambda *_a, **_k: pytest.fail("refit during assessment"),
    )
    result = panel.run(root, out, tasks)
    assert result["training_only"] and not result["promotion"]
    assert sorted(reviews) == [9] * 6 + [12] * 2
    compare = result["aggregate"]["paired"][panel.PAIR]
    assert compare["expected"] == 12
    assert compare["paired"] == 9
    for arm in panel.ARMS:
        a = result["aggregate"]["arms"][arm]
        assert a["abstained"] == 3 and a["forecasted"] == 9
        assert a["reviews"] == {"verified": 4}
        totals = result["work"]["totals"][arm]
        assert totals["timing"]["cpu_seconds"] >= 0
        assert totals["calls"]["search_calls"] > 0
        assert totals["calls"]["search_calls"] == sum(
            r[arm]["calls"]["search_calls"] for r in result["work"]["labels"].values()
        )
    monkeypatch.setattr(
        panel.replay, "_evaluate", lambda *_: pytest.fail("duplicate replay")
    )
    assert panel.run(root, out, tasks) == result
    rows[0]["targets"]["y"][1] += 1
    with pytest.raises(ValueError, match="implementation changed"):
        panel.run(root, out, tasks)


def test_no_assessment_before_paired_locks(tmp_path, monkeypatch):
    tasks, _ = _example(tmp_path, monkeypatch)
    root, out = tmp_path / "train", tmp_path / "scores"
    panel.runner.run(root, 1, tasks)
    monkeypatch.setattr(
        panel.replay, "_evaluate", lambda *_: pytest.fail("premature assessment")
    )
    with pytest.raises(ValueError, match="separate"):
        panel.run(root, root / "scores", tasks)
    p = root / "adaptive" / tasks[0] / "full" / "timing.json"
    prior = p.read_bytes()
    p.write_bytes((root / "control" / tasks[0] / "full" / "timing.json").read_bytes())
    with pytest.raises(ValueError, match="timing"):
        panel.run(root, out, tasks)
    assert not out.exists()
    p.write_bytes(prior)
    (root / "control" / "locked.json").unlink()
    with pytest.raises(FileNotFoundError):
        panel.run(root, out, tasks)
    assert not out.exists()


def test_budget_checks_per_start_and_extra_work():
    # A cross-start transfer could satisfy the total yet violate start 0's allowance.
    record = {
        "calls_per_start": 10,
        "search_calls": 16,
        "attempts": [
            {"start": 0, "calls": 8},
            {"start": 0, "calls": 2},
            {"start": 1, "calls": 6},
        ],
        "adaptive": {
            "start_rescues": 1,
            "restored": 1,
            "probe_calls": 3,
            "pooled_extra_calls": 1,
        },
    }
    assert panel._charges(record, 10)["probe_calls"] == 3
    changed = deepcopy(record)
    changed["attempts"][1]["calls"] += 1
    changed["attempts"][-1]["calls"] -= 1
    with pytest.raises(ValueError, match="allowance"):
        panel._charges(changed, 10)
    record["adaptive"]["restored"] = 2
    with pytest.raises(ValueError, match="counters"):
        panel._charges(record, 10)
    partial = panel._total(
        [
            {
                "calls": {},
                "included_adaptive": {},
                "retained_diagnostics": {},
                "timing": {"elapsed_seconds": None, "cpu_seconds": None},
            }
        ]
    )
    assert partial["timing"]["elapsed_seconds"] is None


def test_symptoms_distinguish_failed_grid_from_failed_start():
    shot = {"stage": "pooled", "start": 0, "calls": 5, "failures": 5, "stop": "failed"}
    fit = {
        "starts": [{}, {}],
        "attempts": [
            shot,
            shot | {"failures": 0, "report": {}, "continuation": {"accepted": True}},
            shot | {"start": 1, "stop": "budget"},
            shot | {"stage": "protected", "stop": "budget"},
        ],
    }
    assert panel._symptoms(fit) == {
        "missing_pooled_replay": 1,
        "all_evaluations_failed": 1,
        "pooled_budget_stops": 1,
        "protected_budget_stops": 1,
        "continuations": 1,
        "accepted_continuations": 1,
    }


def test_common_forecasts_and_no_regression():
    case = _case()
    pair = case["paired"]["revision_minus_control"]
    a, b = case["arms"].values()
    a["decision"]["full"] = b["decision"]["full"] = True
    arms = {"control": a, "adaptive": b}
    assert panel._issues(arms, pair) == []
    b["decision"]["full"] = False
    assert panel._issues(arms, pair) == ["lost_full_fit"]
    b["decision"]["full"] = True
    pair["per_target_delta_nmse"]["signal"] = 1e-8
    assert panel._issues(arms, pair) == ["target/signal"]
    pair["lost"] = ["train_000"]
    assert panel._issues(arms, pair) == ["coverage_or_failure"]
    row = {"status": "forecast", "nmse": 1.5, "per_target": {"a": 1, "b": 2}}
    shared = panel._pair(
        {
            "control": {"A": row, "B": row},
            "adaptive": {
                "A": row | {"nmse": 1.2, "per_target": {"a": 0.2, "b": 2.2}},
                "B": {"status": "failed"},
            },
        }
    )
    assert shared["lost"] == ["B"]
    assert shared["per_target_delta_nmse"] == pytest.approx({"a": -0.8, "b": 0.2})
