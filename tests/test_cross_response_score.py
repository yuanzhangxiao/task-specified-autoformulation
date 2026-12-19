"""Keep omitted events separate from solver decisions and paired training responses."""

from copy import deepcopy
from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.cross_response import score, study


def records():
    fits = {
        "full": {"route": "warning", "chosen": "original"},
        "fold-0": {"route": "original", "chosen": "trial"},
    }
    events = {
        "t": {
            "event": "train_t",
            "route": "warning",
            "status": "forecast",
            "fold": "fold-0",
            "nmse": 0.01,
            "per_target": {"v": 0.01},
            "persistence": {"v": 1.2},
        },
        "s": {
            "event": "train_s",
            "route": "abstain",
            "status": "abstained",
            "fold": "fold-1",
        },
    }
    fits["fold-1"] = {"route": "abstain", "chosen": "original"}
    return score.summarize(events, fits)


def test_incomplete_good_score_never_promoted():
    group = records()
    assert not group["stats"]["passed"]
    assert group["stats"]["abstained"] == 1
    assert group["stats"]["issued"]["nmse"] == 0.01
    assert group["stats"]["nmse"] is None
    challenger = deepcopy(group)
    challenger["events"]["t"].update(status="failed", nmse=None)
    changed = score.changed({"a": group}, {"a": challenger})
    assert changed["failed"] == changed["count"] == 1
    assert changed["after"] is None


def test_scoring_exposes_only_initial_observations(monkeypatch):
    ex = {
        "route": "warning",
        "payload": {"choice": {"model": {"fit": {"scales": {"v": 1.0}}}}},
    }
    event = {
        "trajectory_id": "train_a",
        "time": [0, 1, 2],
        "inputs": {"u": [1, 1, 1]},
        "targets": {"v": [7, 6, 5]},
        "auxiliaries": {},
        "covariates": {},
    }

    def only_start(events):
        assert events == [
            {
                "initial": {"v": 7},
                "time": [0, 1, 2],
                "inputs": {"u": [1, 1, 1]},
                "auxiliaries": {},
                "covariates": {},
            }
        ]
        return [{"v": [7, 6, 5]}]

    monkeypatch.setattr(score.policy, "deploy", lambda *_: only_start)
    assert score._score(event, ex, {}, "selected")["nmse"] == 0.0
    event["targets"]["v"] = [7, 8, 7]
    assert score._score(event, ex, {}, "selected")["nmse"] == 4.0


def test_partial_study_or_swapped_folds_must_fail(tmp_path, monkeypatch):
    specs = {"a": {"full": {"public": "f"}, "fold-0": {"public": "k"}}}
    monkeypatch.setattr(study.parents, "manifest", lambda paths: specs)
    monkeypatch.setattr(study.policy, "implementation", lambda: {})
    from autoformalism.staged_topology import content_hash

    folder = tmp_path / "sealed"
    folder.mkdir()
    s = sealed_write(
        folder / "plan.json", {"config": {"cases": specs, "training_only": True}}
    )
    sealed_write(
        folder / "decisions.json",
        {
            "plan": s["artifact_sha256"],
            "training_only": True,
            "method": content_hash({}),
            "cases": specs,
            "decisions": {"a": {"full": "f"}},
        },
    )
    with pytest.raises(ValueError, match="Missing or extra fold"):
        study.verified(folder, [Path("a")])
    with pytest.raises(ValueError, match="Invalid trial"):
        score.policy.deploy({}, {"artifact_sha256": "wrong"})
