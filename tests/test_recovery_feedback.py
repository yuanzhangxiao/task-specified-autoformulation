"""Nonlinear state feedback is nested, training-only and checked at both terminals."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import fit_protection
from scripts import recovery_feedback as feedback
from scripts.recovery_search import replay
from tests.test_candidate_fitting import _case
from tests.test_scalar_recovery_terms import _forecast


def test_no_observed_future_used_in_feedback():
    c, s, t = _case()
    before = deepcopy((c, s, t))
    arms = feedback.alternatives(c, s, t)
    assert [name for name, _ in arms] == ["feedback-state", "feedback-cross"]
    assert feedback.alternatives(c, s, t[::-1]) == arms
    for _, child in arms:
        assert "y" in child["graph"]["sources"]["y"]
        assert feedback.alternatives(c, child, t) == []
        expected = _forecast(s, t)
        np.testing.assert_allclose(_forecast(child, t), expected)
        child["formula"]["parameters"]["feedbackGain0"] = 0.1
        p = _forecast(child, t)
        assert not np.allclose(p, expected)
        changed = deepcopy(t)
        changed[0]["targets"]["y"][-1] = 100
        np.testing.assert_allclose(_forecast(child, changed), p)
    assert (c, s, t) == before


def test_reject_other_splits_and_abstain_on_restricted_or_flat_targets():
    c, s, t = _case()
    assert (
        feedback.alternatives(
            c | {"directions": [{"driver": "d", "expected_sign": 1}]}, s, t
        )
        == []
    )
    assert feedback.recover(None, {"route": "original"}, "demo") == {}
    for event in t:
        event["targets"]["y"] = [1] * 4
    assert feedback.alternatives(c, s, t) == []
    t[-1]["trajectory_id"] = "validation_3"
    with pytest.raises(ValueError, match="unique train"):
        feedback.alternatives(c, s, t)


def test_protected_terminal_fit_and_resume(tmp_path, monkeypatch):
    c, s, t = _case()
    e = feedback._engine(c, s, t, 100, 4)
    reference = replay(e, s["formula"]["parameters"])["report"]
    packet = {
        "spec": s,
        "contract": c,
        "train": t,
        "report": reference,
        "fit": s["formula"],
        "route": "warning",
        "packet_sha256": "unit",
        "label": "demo",
    }
    result = feedback.recover(tmp_path, packet, "unit")
    assert result["feedback-state"]["nmse"] < reference["nmse"]
    for name, arm in result.items():
        if "model" in arm:
            path = tmp_path / "demo" / name / "attempts.json"
            a, b = json.loads(path.read_text())["attempts"]
            assert a["initial"] != b["initial"]
            for attempt in (a, b):
                assert attempt["terminal_matches"]
                assert not attempt["violations"]
                assert not fit_protection.violations(reference, attempt["report"])
    monkeypatch.setattr(feedback, "_solve", lambda *args: pytest.fail("recomputed"))
    assert feedback.recover(tmp_path, packet, "unit") == result
