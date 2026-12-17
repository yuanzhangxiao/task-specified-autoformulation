"""Training-only regression tests for domain auditing."""

import numpy as np
import pytest

from scripts import audit_joint_domain as audit


def _example(initial):
    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["u"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": "gain * u"},
            "parameters": {"gain": 2.0},
            "initializers": {},
        },
    }
    rows = audit._rows(
        [
            {
                "trajectory_id": "train_001",
                "time": [0, 1],
                "targets": {"y": [initial, -99]},
                "inputs": {"u": [-1, 1]},
                "covariates": {},
                "auxiliaries": {},
            }
        ],
        "train",
    )
    endpoint = {
        "stage": "protected",
        "start": 0,
        "steps": 4,
        "parameters": {"gain": 1.0},
        "terminal": {"gain": 1.0},
        "replay_reasons": [],
    }
    return spec, rows, ["y"], endpoint


def test_intersample_dip_from_training_endpoint():
    pytest.importorskip("casadi")
    # y = 1/8 - t + t^2 is positive at both knots. The measured final target
    # and the formula's proposed gain must never substitute for free replay.
    result = audit._audit_attempt(*_example(0.125))
    assert result["grids"][0]["negative_events"] == []
    assert result["grids"][1]["targets"]["y"]["minimum"] == pytest.approx(0.125)
    interval = result["violations"][0]["local_refinement"][-1]
    assert interval["minimum"] == pytest.approx(-0.125)
    assert interval["time"] == 0.5
    brackets = interval["negative_brackets"][0]
    for key, t in zip(
        ("entry", "exit"), np.sort(np.roots([1, -1, 0.125])), strict=True
    ):
        lo, hi = brackets[key]
        assert lo <= t <= hi
        assert hi - lo == 1 / 4096


def test_no_negative_and_bad_parameters():
    pytest.importorskip("casadi")
    spec, rows, names, attempt = _example(0.5)
    assert not audit._audit_attempt(spec, rows, names, attempt)["violations"]
    attempt["terminal"]["gain"] = 0
    with pytest.raises(ValueError, match="differs"):
        audit._audit_attempt(spec, rows, names, attempt)


def test_several_excursions_with_open_boundaries():
    assert audit._crossings(np.arange(6), np.array([-1, 0, 1, -1, 1, -1])) == [
        {"entry": None, "exit": [0, 1]},
        {"entry": [2, 3], "exit": [3, 4]},
        {"entry": [4, 5], "exit": None},
    ]


def test_missing_protected_start_fails_closed(tmp_path, monkeypatch):
    spec, rows, names, attempt = _example(0.5)
    fits = {"original": {"attempts": [attempt], "starts": [{}, {}]}}
    monkeypatch.setattr(audit, "_load", lambda path: (spec, rows, names, fits))
    with pytest.raises(ValueError, match="Missing"):
        audit.audit(tmp_path)


def test_invalid_completion_digest_prevents_replay(tmp_path):
    (tmp_path / "completed.json").write_text('{"artifact_sha256":"invalid"}')
    with pytest.raises(ValueError, match="digest differs"):
        audit.audit(tmp_path)


@pytest.mark.parametrize(
    "task,index", [("../other", 0), ("t2-hard", -1), ("t2-easy", True)]
)
def test_parent_key_is_checked_before_path_access(tmp_path, task, index):
    with pytest.raises(ValueError, match="Invalid task or parent index"):
        audit.load_parent(tmp_path, task, index)


def test_load_second_parent_and_reject_changed_training(tmp_path, monkeypatch):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from autoformalism.staged_topology import content_hash

    base = tmp_path / "demo/full"
    contract, train, spec = (
        {"targets": ["y"]},
        [{"trajectory_id": "train_001"}],
        {"id": 1},
    )
    original = {"input_sha256": content_hash([contract, spec, train])}
    retry = original | {"rerun": True}
    recovery = {
        "declined_result": retry,
        "result": None,
        "parent_sha256": content_hash(original),
    }
    parent = {
        "id": "p01",
        "spec_sha256": content_hash(spec),
        "original_sha256": content_hash(original),
        "recovery_sha256": content_hash(recovery),
    }
    data = {"train": "training digest"}
    plan = sealed_write(tmp_path / "plan.json", {"cases": {"demo": {"data": data}}})
    local = sealed_write(base / "plan.json", {"input": data})
    intake = sealed_write(base / "intake.json", {"contract": contract})
    sealed_write(base / "roster.json", {"result": {"candidates": [{}, spec]}})
    sealed_write(base / "fits/p01.json", {"result": original})
    sealed_write(base / "recovery/p01.json", {"result": recovery})
    decision = sealed_write(
        base / "decision.json",
        {
            "training_only": True,
            "plan": local["artifact_sha256"],
            "intake": intake["artifact_sha256"],
            "branches": [{}, {"parent": parent}],
        },
    )
    sealed_write(
        tmp_path / "completed.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {"demo/full": decision["artifact_sha256"]},
        },
    )
    monkeypatch.setattr(audit, "_input", lambda task, omit: ("", train, data))
    assert audit.load_parent(tmp_path, "demo", 1) == (
        contract,
        train,
        spec,
        original,
        retry,
    )
    train[0]["trajectory_id"] = "train_changed"
    with pytest.raises(ValueError, match="differ"):
        audit.load_parent(tmp_path, "demo", 1)
