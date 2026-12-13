"""Gate, selection, and warm-start isolation for the shared repair experiment."""

import pytest

from scripts import run_input_transfer as run


def test_prefer_simplest_adequate_option_then_error():
    def make(n, error, passed):
        return {
            "spec": {"revision": {"free": list(range(n))}},
            "audit": {
                "reasons": [] if passed else ["unexplained"],
                "targets": {"output": {"error_sd": error}},
            },
        }

    attempts = {"direct": make(1, 0.01, False)}
    assert run._rank(attempts, "output") is None
    attempts.update(filtered=make(2, 0.08, True), both=make(3, 0.02, True))
    assert run._rank(attempts, "output") == "filtered"


def test_omitted_evaluation_rejects_overlap():
    case = {"selected": "direct", "fit_ids": ["train_event"]}
    with pytest.raises(ValueError, match="Overlapping"):
        run._score(case, {}, [{"trajectory_id": "train_event"}], {})


def test_handoff_uses_only_verified_natural_training_edits(tmp_path, monkeypatch):
    rows = [{"trajectory_id": "train_case"}]
    spec = {"formula": {"parameters": {"gain": 0.0}}}
    attempt = {
        "spec": spec,
        "fit": {"parameters": {"gain": 1.0}},
        "audit": {"reasons": []},
    }
    value = {
        "selected": "direct",
        "attempts": {"direct": attempt},
        "fit_ids": ["train_case"],
        "task": "system",
        "panel": "A",
        "parent_id": "r",
        "finding": {"pairs": []},
    }
    entries = {}
    for kind in ["control", "natural"]:
        receipt = run.sealed_write(
            tmp_path / "cases" / (kind + ".json"), {"result": value | {"kind": kind}}
        )
        entries[kind] = receipt["artifact_sha256"]
    frozen = {"cases": entries, "artifact_sha256": "metadata"}
    setup = {"contracts": {"system": {}}, "omitted": {"A": ["train_other"]}}
    monkeypatch.setattr(run.checks, "preflight", lambda *_: {"reasons": []})
    run._handoff(tmp_path, frozen, setup, {"system": rows})
    warm = run.sealed_read(tmp_path / "warm-starts.json")["models"]
    assert list(warm) == ["natural"]
    assert warm["natural"]["spec"]["formula"]["parameters"] == {"gain": 1.0}
    assert warm["natural"]["fit_data_sha256"] == run.content_hash(rows)
    setup["omitted"]["A"] = ["train_case"]
    with pytest.raises(ValueError, match="Unsafe"):
        run._handoff(tmp_path, frozen, setup, {"system": rows})
    entries["control"] = "altered"
    with pytest.raises(ValueError, match="Changed fitting evidence"):
        run._handoff(tmp_path, frozen, setup, {"system": rows})


def test_unreliable_parent_is_never_used(monkeypatch):
    monkeypatch.setattr(
        run.common, "nominate", lambda *args, **kwargs: pytest.fail("nominated")
    )
    case = {"fit": None, "spec": {}, "reasons": ["no qualified rollout"]}
    assert run._run_case(case, [], {})["reason"] == "unqualified parent"
