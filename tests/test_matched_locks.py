"""Rebuild paired training choices without inspecting excluded readings."""

import pytest

from autoformalism.benchmarks.audited_release import seal
from scripts import matched_locks as locks
from tests.test_response_rehearsal import _example


def _publish(path, train):
    raw = [row.copy() for row in train]
    for row in raw:
        row["external_inputs"] = row.pop("inputs")
        row["fixed_covariates"] = row.pop("covariates")
    seal(path, {"name": "train", "rows": raw})


def test_fold_replay_and_abstention_preserve_training_boundaries(tmp_path, monkeypatch):
    tasks, train = _example(tmp_path, monkeypatch, rare=True)
    (task,) = tasks
    source, root = tmp_path / "joint", tmp_path / "rehearsal"
    locks.study.base.run(source, tasks=tasks, guarded=True)
    original = locks.study.run(root, tasks=tasks, reuse=source, protected=True)
    path = tmp_path / task / "train.json"
    _publish(path, train)
    before = (root / "locked.json").read_bytes()

    def forbidden(*_, **__):
        pytest.fail("Unexpected all-event loader or refit")

    monkeypatch.setattr(locks.study.engine, "_input", forbidden)
    monkeypatch.setattr(
        locks.study.engine.candidate_fitting, "fit_candidate", forbidden
    )
    inventory = locks.index(root)
    assert inventory["choices"] == original["choices"]
    assert inventory["labels"] == sorted(original["choices"])
    assert inventory["artifact_sha256"] == original["artifact_sha256"]
    with pytest.raises(ValueError, match="Unknown"):
        locks.load(root, "../evaluation")

    decode = locks.json.loads
    decoded = []

    def monitored(raw, *args, **kwargs):
        item = decode(raw, *args, **kwargs)
        if isinstance(item, dict) and "trajectory_id" in item:
            decoded.append(item["trajectory_id"])
        return item

    monkeypatch.setattr(locks.json, "loads", monitored)
    for label in inventory["labels"]:
        decoded.clear()
        row = locks.load(root, label)
        assert row.pop("packet_sha256") == locks.content_hash(row)
        assert row["events"] == inventory["events"][label]
        assert row["omitted"] == inventory["splits"][label]
        assert not set(row["events"]) & set(row["omitted"])
        assert row["choice_sha256"] == original["choices"][label]
        if "train_11" in row["omitted"]:
            assert row["status"] == "abstain"
            assert row["reason"] == "missing schedule evidence"
            assert "model" not in row and "fit" not in row and not decoded
            assert row["work"]["search_calls"] == 0
        else:
            assert row["status"] == "ready" and row["numerical_agreement"]
            assert row["decision"]["action"] == row["action"] == "retain"
            assert row["fit"] == row["model"]["fit"] == row["report"]["fit"]
            assert decoded == row["events"]
            assert row["train"] == sorted(
                [r for r in train if r["trajectory_id"] in decoded],
                key=lambda r: r["trajectory_id"],
            )
            assert row["work"]["search_calls"] > 0
    assert (root / "locked.json").read_bytes() == before
    # An invalid upstream receipt is not an abstention.
    target = root / task / "full" / "coverage.json"
    target.write_bytes((root / task / "fold-1" / "coverage.json").read_bytes())
    with pytest.raises(ValueError, match="Unbound"):
        locks.load(root, f"{task}/full")


def test_changed_subset_or_ambiguous_row_never_replays(tmp_path, monkeypatch):
    tasks, train = _example(tmp_path, monkeypatch)
    (task,) = tasks
    path = tmp_path / task / "train.json"
    data = locks.study.engine._input(task, [train[-1]["trajectory_id"]])[2]
    train[0]["targets"]["y"][0] += 0.25
    _publish(path, train)
    with pytest.raises(ValueError, match="complement"):
        locks._input(task, data, {})
    other = tmp_path / "duplicate.json"
    _publish(other, [*train, train[0]])
    with pytest.raises(ValueError, match="duplicate"):
        locks._subset(other, data["events"])


def test_retries_probes_and_failed_confirmations_are_charged_once():
    parent = {"search_calls": 16, "retry_calls": 4, "sensitivity_calls": 3}
    joint = {
        "branches": [{"parent": parent, "trials": [], "probe_calls": 2}],
        "fits": 1,
        "work": parent | {"probe_calls": 2, "search_calls": 18},
    }
    arm = {"starts": [{"shot": {"calls": n}} for n in (7, 8)]}
    failed = {
        "trials": {"p": {"arms": [arm, {"skip": "preflight"}]}},
        "confirmation": {
            "search_calls": 14,
            "stages": [
                {"attempts": [{"calls": 5}, {"calls": 4}], "calls": 9},
                {"attempts": [{"calls": 2}, {"calls": 3}], "calls": 5},
            ],
        },
    }
    assert locks._work(joint, failed) == {
        "search_calls": 47,
        "joint_calls": 18,
        "retry_calls": 4,
        "probe_calls": 2,
        "restricted_calls": 15,
        "protected_calls": 14,
        "protected_retry_calls": 5,
        "sensitivity_calls": 3,
    }
    failed["confirmation"]["search_calls"] += 1
    with pytest.raises(ValueError, match="protected"):
        locks._work(joint, failed)
    joint["work"]["search_calls"] += 1
    with pytest.raises(ValueError, match="joint"):
        locks._work(joint, {})
