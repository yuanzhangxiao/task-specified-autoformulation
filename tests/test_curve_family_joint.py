"""Keep protected comparisons and skip logic the same when menus are pooled."""

import numpy as np
import pytest

from scripts.curve_families import compete, fit, interventions, joint, positive, search
from scripts.shape_screen.limits import Pair


def test_expansion_retains_starter_and_equates_the_number_of_argument_slots():
    assert not joint.menus([])
    prior = joint.menus(None)
    updated = joint.menus(["X**3", "X*(Y-1)", "sin(X)"])
    assert updated["proposed"] == (*search.SEED, "X**3", "X*(Y-1)", "sin(X)")
    assert updated["arity"] == (*search.SEED, "sin(X)", "Y*sin(X)", "tanh(X)")
    assert set(prior["wide"]) < set(updated["combined"])
    assert updated["combined"].count("sin(X)") == 1
    with pytest.raises(ValueError):
        joint.menus(["2+unknown(X)"])


def test_pairs_only_follow_a_fully_blocked_projection(tmp_path, monkeypatch):
    entry = {"location": "out", "port": 1, "parts": 4}
    args = (tmp_path, "key", entry, "", {}, [], {}, search.SEED)
    called = []
    saved = {"status": "no adequate mandatory comparison"}
    monkeypatch.setattr(joint.protected, "replay", lambda *_: saved)
    monkeypatch.setattr(joint.safeguards, "case", lambda *_: {})
    monkeypatch.setattr(
        joint.tandem, "trial", lambda *x: called.append(x[3]) or {"selected": 0}
    )
    assert "one" not in joint._test(*args)
    first = {"index": 0, "selected": None}
    saved.update(
        {"status": "checked", "base": 1, "sites": {"out": {"proposed": first}}}
    )
    assert joint._test(*args)["two"] is None and not called
    first["index"] = None
    result = joint._test(*args)
    assert called == ["out"] and result["two"]["selected"] == 0
    pair = {"out": {"proposed": {"selected": 0}}}
    joint.verify_replay(result, saved, pair, "out", "proposed")
    with pytest.raises(ValueError, match="reproduce"):
        joint.verify_replay(result, saved, {}, "out", "proposed")
    with pytest.raises(ValueError, match="protection status"):
        joint.verify_replay(
            result, {"status": "unresolved parent"}, {}, "out", "proposed"
        )


@pytest.mark.parametrize("strong", [False, True])
def test_an_eligible_single_does_not_hide_a_better_compensating_pair(strong):
    # Two individually forbidden corrections cancel in the protected difference.
    # A third correction preserves the difference while addressing only the tail.
    signal = np.array([[0.0], [2.0], [1.0]])
    contrast = signal / 2
    zero = np.zeros_like(signal)
    allowed = signal if strong else np.array([[0.0], [0.0], [1.0]])
    columns = [
        np.stack([allowed, d + signal, d - signal], axis=2)
        for d in (contrast, zero, zero)
    ]
    result = compete.nominate([signal] * 3, columns, np.ones(1), [Pair(0, 1, 0, 1, 1)])
    assert result["one"]["index"] == 0
    assert result["two"]["best"]["indices"] == [1, 2]
    assert result["single_reduction"] == pytest.approx(2.5 if strong else 0.5)
    assert result["paired_reduction"] == pytest.approx(2.5)
    assert result["choice"] == ("one" if strong else "two")


def test_competition_cannot_spend_another_budget_after_a_rejected_trial():
    old = {"status": "checked", "base": 0.8, "one": {"index": 0}}
    data = {"choice": "two", "trial": {"attempts": [{}] * 3, "selected": None}}
    assert compete.decide(old, lambda: data)["nmse"] == 0.8
    data["trial"]["attempts"].append({})
    with pytest.raises(ValueError, match="Too many"):
        compete.decide(old, lambda: data)
    old["one"]["index"] = None
    old["two"] = {"best": None, "attempts": [], "selected": None}
    unchanged = compete.decide(old, lambda: pytest.fail("Repeated a finished fit"))
    assert unchanged["choice"] == "none"


def test_replay_with_masked_targets_verifies_the_model_score_and_coefficient():
    pytest.importorskip("casadi")
    box = positive.make("attenuation")["case"]
    baseline = fit.reference(box)
    score = baseline["scores"]["nmse"]
    results = interventions.replay(box, "y", [], 8, score)
    assert len(results) == 10
    for row in baseline["curves"]:
        assert results[row["trajectory_id"]]["pred"] == row["predicted"]
    with pytest.raises(ValueError, match="failed to reproduce"):
        interventions.replay(box, "y", [], 8, score + 1)
    bad = {"new_term": "y", "coefficient": "other", "value": 1}
    with pytest.raises(ValueError, match="Different coefficient"):
        interventions.replay(box, "y", [bad], 8, score)
