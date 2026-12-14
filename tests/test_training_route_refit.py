"""Fixed-equation refits must derive comparisons from the training split."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import training_route_refit as fit
from scripts import assess_training_route_refit as review
from scripts import challenge_training_route_refit as extra
from tests.test_staged_fitting import _example


def example():
    contract, spec, rows = _example()
    contract["required_inputs"] = ["u"]
    return contract, spec, rows


def test_refits_recover_signed_contrast_from_distinct_starts():
    contract, spec, rows = example()
    spec["formula"]["parameters"]["b"] *= -1
    original = deepcopy(spec)
    search, starts, request = fit.prepare(contract, spec, rows)
    assert (request["driver"], request["target"]) == ("u", "y")
    assert len(request["pairs"]) == 2
    for pair in request["pairs"]:
        assert (pair["start"], pair["peak_time"], pair["observed"]) == (1, 2, 2)
        assert pair["predicted"] < 0
    assert starts["supplied"] != starts["perturbed"]
    before = review.inspect(search.e, request, starts["supplied"])
    arms = {}
    for arm in fit.ARMS:
        trials = {k: search.run(s, arm) for k, s in starts.items()}
        for t in trials.values():
            assert t["parameters"] == pytest.approx({"a": 1, "b": 2, "c": 0.4})
            assert t["jacobians"] <= t["calls"] <= fit.LIMIT
        arms[arm] = review.assess_arm(search.e, request, before, trials)
        assert arms[arm]["recovered"]
    assert review.decision(request, "direct", arms)["status"] == "recovered"
    assert spec == original


@pytest.mark.parametrize("objective", ["ordinary", "protected", "threshold"])
def test_objective_and_guard_derivatives(objective):
    search, starts, request = fit.prepare(*example())
    e = search.e
    if objective == "threshold":
        before = e.replay({"parameters": starts["supplied"]})[1]
        search = extra.Challenge(e, before, request)
    search.protect = objective != "ordinary"
    zero = np.zeros(len(search.names))
    matrix = search.evaluate(zero, True)[2]
    for j, d in enumerate(np.eye(len(zero))):
        a, b = [search.evaluate(d * step)[2][:, 0] for step in (1e-6, -1e-6)]
        np.testing.assert_allclose(
            (a - b) / 2e-6, matrix[:, 1 + j], atol=1e-8, rtol=1e-6
        )
    if objective == "ordinary":
        obj = review.inspect(e, request, starts["supplied"])
        assert matrix[0, 0] == pytest.approx(obj["nmse"])
    np.testing.assert_array_equal(extra.violation(np.array([0.0, 1.0]), 0.5), [0, 0])


def test_budget_is_not_a_stop_and_absent_path_is_separate(monkeypatch):
    search, starts, request = fit.prepare(*example())
    before = review.inspect(search.e, request, starts["supplied"])
    monkeypatch.setattr(fit, "LIMIT", 1)
    trials = {k: search.run(s, "protected") for k, s in starts.items()}
    for trial in trials.values():
        assert trial["stop"] == "budget"
        assert trial["calls"] == trial["jacobians"] == 1
        assert trial["parameters"] == starts["supplied"]
    arm = review.assess_arm(search.e, request, before, trials)
    assert not arm["paired_stop"]
    both = dict.fromkeys(fit.ARMS, arm)
    unresolved = review.decision(request, "indirect", both)
    assert unresolved["retain"] == "original"
    assert not unresolved["review_equations"]
    assert review.decision(request, "absent", both)["review_equations"]
    with pytest.raises(ValueError, match="Incomplete"):
        review.decision(request, "absent", {"protected": arm})
    with pytest.raises(ValueError, match="alternate start"):
        review.assess_arm(search.e, request, before, {})


def test_reject_unresolved_exposure_and_nontraining_rows():
    contract, spec, rows = example()
    rows[2]["targets"]["y"] = rows[1]["targets"]["y"]
    with pytest.raises(ValueError, match="single-exposure"):
        fit.prepare(contract, spec, rows)
    rows[2]["trajectory_id"] = "val_00"
    with pytest.raises(ValueError, match="train"):
        fit.prepare(contract, spec, rows)


def test_per_event_and_secondary_direction_loss_undo_gains():
    search, starts, request = fit.prepare(*example())
    before = review.inspect(search.e, request, starts["supplied"])
    after = deepcopy(before)
    after["all_contrasts"]["u"]["y"]["pairs"][0]["correct_direction"] = False
    after["by_event"]["train_0"] *= 1.11
    assert review.regressions(before, after, "u") == [
        "by_event/train_0",
        "lost_direction/y",
    ]


def test_guarded_followup_supersedes_preliminary_feedback_only_without_losses():
    from scripts import finalize_training_route_refit as end

    search, _starts, request = fit.prepare(*example())
    before = review.inspect(search.e, request, {"a": 1.0, "b": 2.0, "c": 0.4})
    assert len(end.guard_windows(search.e, before)) == 2
    assert not end.lost(before, before)
    after = deepcopy(before)
    pair = after["all_contrasts"]["u"]["y"]["pairs"][0]
    pair["adequate"] = False
    assert end.lost(before, after) == [["u", "y", "train_0", "train_2", "adequate"]]
    primary = {
        "original": before,
        "feedback": {
            "driver": request["driver"],
            "status": "persistent_disagreement",
            "review_equations": True,
            "feedback": "Revise",
        },
        "arms": {},
    }
    threshold = {
        "result": {
            "recovered": True,
            "paired_stop": True,
            "branches": {"supplied": before, "perturbed": after},
        }
    }
    withloss = end.feedback(primary, threshold)
    assert not withloss["review_equations"]
    assert withloss["retain"] == "original"
    guarded = deepcopy(threshold)
    guarded["result"]["branches"]["perturbed"] = before
    decision = end.feedback(primary, threshold, guarded)
    assert decision["retain"] == "guarded"
    assert decision["feedback"] is None
    pair["peak_time"] += 1
    with pytest.raises(ValueError, match="Changed exposure"):
        end.lost(before, after)
