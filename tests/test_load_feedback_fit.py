"""Training-only receipt checks on a synthetic system with renamed variables."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import load_feedback_fit as adapter
from scripts import protected_response as protected
from scripts import run_response_rehearsal as study
from tests.test_protected_response import _restricted
from tests.test_response_rehearsal import _example


def test_keeps_locked_abstentions_and_ordinary_fits(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch, rare=True)
    joint, root = tmp_path / "joint", tmp_path / "rehearsal"
    study.base.run(joint, tasks=tasks, guarded=True)
    locked = study.run(root, tasks=tasks, reuse=joint, protected=True)

    # Loading decisions with no eligible triplet needs no trajectory access.
    def rejected(*args, **kwargs):
        pytest.fail("unexpected training data access")

    monkeypatch.setattr(study.engine, "_input", rejected)
    splits = study.base.splits([r["trajectory_id"] for r in rows])
    assert adapter.labels(root) == sorted(locked["choices"])
    for fold, omit in splits.items():
        label = f"{tasks[0]}/{fold}"
        row = adapter.load(root, label)
        assert row["omitted"] == omit
        assert not set(row["events"]).intersection(omit)
        assert "fit" not in row
        if "train_11" in omit:
            assert (
                row["status"] == "abstain"
                and row["reason"] == "missing schedule evidence"
            )
            assert row["blockers"]
        else:
            assert row["status"] == "unsupported"
            assert row["action"] == "retain" and row["numerical_agreement"]
    with pytest.raises(ValueError, match="Unknown rehearsal label"):
        adapter.load(root, "../evaluation")
    # A different, still sealed fold must not substitute for the original.
    full = root / tasks[0] / "full"
    (full / "coverage.json").write_bytes(
        (root / tasks[0] / "fold-0" / "coverage.json").read_bytes()
    )
    with pytest.raises(ValueError, match="training complement"):
        adapter.load(root, f"{tasks[0]}/full")


def test_replay_reads_both_starts_and_never_reruns_a_missing_fit(tmp_path, monkeypatch):
    args = _restricted(tmp_path)
    receipt, choice = protected.confirm(tmp_path, "pin", *args)
    packet, _, (spec, parent), pair = args
    model = choice["model"]

    def reject(*args, **kwargs):
        pytest.fail("feedback must never run an optimizer")

    monkeypatch.setattr(adapter.release, "_attempt", reject)

    def replay(m=model, a=receipt):
        return adapter._replay(
            tmp_path / "protected",
            "pin",
            m,
            a,
            packet["train"],
            (spec, parent["fit"]),
            parent["seed"],
            pair,
        )

    result = replay()
    assert result["report"]["fit"] == model["fit"]
    assert result["report"]["nmse"] == receipt["row"]["nmse"]
    assert result["original"]["fit"]["parameters"] == parent["fit"]["parameters"]
    assert (
        result["restricted"]["fit"]["parameters"]
        == model["spec"]["formula"]["parameters"]
    )
    bad = deepcopy(model)
    bad["fit"]["parameters"]["b"] += 1
    with pytest.raises(ValueError, match="agreed terminal"):
        replay(m=bad)
    bad = deepcopy(receipt)
    bad["stages"][-1]["agreement"] = False
    with pytest.raises(ValueError, match="independent terminal"):
        replay(a=bad)
    directory = tmp_path / "protected"
    step = receipt["stages"][-1]["steps"]
    missing = directory / f"grid{step}-start1.json"
    first = directory / f"grid{step}-start0.json"
    missing.unlink()
    with pytest.raises(FileNotFoundError):
        replay()
    assert not missing.exists()
    assert sealed_read(first)["result"]["terminal_matches"]
    missing.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="lineage"):
        replay()


def test_failed_attempts_can_explain_abstention_but_never_supply_parameters():
    row = {
        "status": "abstain",
        "reason": "no_eligible_fit",
        "numerical_agreement": None,
    }
    failed = {
        "reasons": ["between-sample domain"],
        "shot": {"parameters": {"gain": 10}},
    }
    trials = {
        "first": {"skip": "no replayable fit"},
        "second": {"arms": [{"starts": [failed, failed]}]},
    }
    outcome = adapter._withheld(row.copy(), {"trials": trials})
    assert outcome["diagnosis"] == ["between-sample domain", "no replayable fit"]
    assert outcome["status"] == "abstain" and "fit" not in outcome
    audit = {
        "action": "retain_restricted_for_diagnosis",
        "reasons": ["unresolved protected continuation"],
        "stages": [{"agreement": False}],
    }
    outcome = adapter._withheld(row.copy(), {"confirmation": audit, "trials": trials})
    assert outcome["status"] == "numerically_unresolved"
    assert outcome["numerical_agreement"] is False
    assert outcome["action"] == audit["action"] and "fit" not in outcome
