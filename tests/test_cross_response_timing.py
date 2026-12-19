"""The exploratory refinement must preserve each earlier qualified response."""

import pytest

from scripts.cross_response import timing, timing_score


def item(phase=5, loss=0.4, ok=True, pass_exact=True, slot=0):
    return {
        "exact": {"passed": pass_exact},
        "id": f"trial/{slot}",
        "slot": slot,
        "complexity": [1],
        "audit": {
            "eligible": ok,
            "protected": True,
            "nmse": 0.1,
            "primary": {
                "relative_rmse": loss,
                "shape": {"timing_error": phase},
                "on": "x1",
                "off": "x0",
                "driver": "u",
                "target": "z",
            },
        },
    }


def slots(*items):
    return [{"record": v} for v in items]


def test_two_training_losses_cannot_compensate():
    parent = item()
    trials = slots(
        item(6, 0.3),
        item(3, 0.5),
        item(2, 0.2, False),
        item(2, 0.2, True, False),
        None,
        item(),
        item(5, 0.4 - 1e-10),
    )
    assert timing.select(parent, trials) is parent
    assert timing.select(None, trials[2:5]) is None
    assert timing.select(None, trials)["audit"]["primary"]["relative_rmse"] == 0.3
    new = item(5, 0.3)
    assert timing.select(parent, slots(item(4, 0.35), new)) is new
    faster = item(4, 0.3)
    assert timing.select(parent, slots(faster, new)) is faster


def test_bad_or_unrelated_report_rejected():
    other = item(2, 0.2)
    other["audit"]["primary"]["target"] = "w"
    with pytest.raises(ValueError, match="Different response"):
        timing.prefer(other, item())
    with pytest.raises(ValueError, match="Invalid contrast"):
        timing.prefer(item(0, float("nan")), None)
    with pytest.raises(ValueError, match="Unqualified"):
        timing.select(item(ok=False), [])


def test_warm_start_is_separate_from_admission():
    fail = item(1, 0.1, ok=False)
    regular = item()
    changed = item(0, 0.0, ok=False, pass_exact=False)
    assert timing.warm_start({"attempts": slots(None, fail, regular)}) is regular
    assert timing.warm_start({"attempts": slots(fail, changed)}) is fail
    fail["audit"]["protected"] = False
    assert timing.warm_start({"attempts": slots(fail, None)}) is None


def test_protection_counts_joint_sample_and_distinguishes_failures():
    a = {"status": "forecast", "predicted": {"y": [1, 2], "k": [4, 3]}}
    b = {"status": "forecast", "predicted": {"y": [1, 4], "k": [4, 3]}}
    assert timing_score._verify_output(a, b, ["k"]) == 2
    with pytest.raises(ValueError, match="Protected forecast"):
        timing_score._verify_output(a, b, ["y"])
    assert timing_score._verify_output(a, {"status": "failed"}, ["k"]) == 0
