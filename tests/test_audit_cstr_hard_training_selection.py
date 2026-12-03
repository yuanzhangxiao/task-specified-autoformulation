"""Training rotation, rank-eligibility and exact resume checks."""

import json

import pytest

pytest.importorskip("casadi")
from scripts import audit_cstr_hard_training_selection as audit


def test_no_exposed_events_in_any_holdout():
    ids = [f"train_{i:03d}" for i in range(16)]
    for panels in audit.rotations(ids[::-1], ids[::2]).values():
        assert sorted(i for fold in panels for i in fold) == ids[1::2]
    with pytest.raises(ValueError):
        audit.rotations(["val_001", *ids[1:]], ids[::2])
    with pytest.raises(ValueError):
        audit.rotations(ids, ids[:7])


def test_train_only_and_deterministic_resume(tmp_path, monkeypatch):
    public = tmp_path / "task"
    public.mkdir()
    for name in ("train.json", "proposer_prompt.txt", "specification.json"):
        (public / name).write_text("{}")
    ids = [f"train_{i:03d}" for i in range(16)]
    reads, calls = [], []

    def rows(path, split):
        assert split == "train"
        reads.append(split)
        return dict.fromkeys(ids)

    def assess(spec, names, target, rows, held):
        assert all(i in ids[1::2] for i in held)
        calls.append(held)
        return {"events": {i: {"nmse": spec["nmse"], "joint_pass": True} for i in held}}

    monkeypatch.setattr(audit.original.discovery, "load_rows", rows)
    monkeypatch.setattr(
        audit.original.discovery, "metadata", lambda p: ("T", {"T": "K"})
    )
    monkeypatch.setattr(
        audit.original,
        "provenance",
        lambda *a: {
            "models": {
                "a": {"nmse": 0.05},
                "b": {"nmse": 0.01},
                "c": {"nmse": 0, "ambiguous": True},
            }
        },
    )
    monkeypatch.setattr(
        audit.original.replies.worker,
        "load_manifest",
        lambda path: {"sha256": "x", "fit_events": ids[::2]},
    )
    monkeypatch.setattr(audit, "_assess", assess)
    root = tmp_path / "outputs"
    first = audit.run(root, public, public)
    assert all(v["ranking"] == ["b", "a"] for v in first.values())
    assert len(calls) == 20
    assert audit.run(root, public, public) == first
    assert len(calls) == 20 and reads == ["train", "train"]
    assert (
        json.loads((root / "plan.json").read_text())["primary"] == "leave_one_event_out"
    )


def test_requires_all_finite_forecasts_to_enter_ranking():
    assert audit._summary({"x": {"error": "nonfinite"}}, {"x"})["mean_nmse"] is None
    assert audit._summary({}, {"x"})["mean_nmse"] is None


def test_groups_use_input_direction_and_ignore_timing_and_target():
    from scripts.audit_cstr_hard_grouped_selection import input_groups

    rows = {
        k: {"supplied": {"u": u}}
        for k, u in [
            ("a", [1, 2, 1]),
            ("b", [1, 1, 3]),
            ("c", [1, 1, 0]),
            ("d", [1, 1, 1]),
        ]
    }
    assert input_groups(rows, ["a", "b", "c", "d"]) == {
        "u+": ["a", "b"],
        "u-": ["c"],
        "constant": ["d"],
    }
