"""Count unsuccessful invitations, never treating a missing loss as a zero."""

from copy import deepcopy

from scripts.joint_fitting import report, run


def test_loss_pairs_and_activity_losses_are_separate_from_rescues():
    stages = {
        "full": {"limit": 32, "calls": 6, "unstable": 0, "status": "trf_2"},
        "repair": {"limit": 4, "calls": 0, "unstable": 0, "status": "unused"},
    }
    alt = deepcopy(stages)
    alt["window"] = {"limit": 10, "calls": 4, "unstable": 1, "status": "trf_1"}
    alt["full"]["limit"] = 22

    def edge(a, b, sign):
        return {"source": a, "target": b, "sign": sign, "active": sign != "zero"}

    w = {"local": 6, "rollout": 10, "audits": 2, "unstable": 0}
    old = {
        "theta": [0.2],
        "loss": 1.0,
        "issues": [],
        "work": w,
        "edges": [edge("a", "b", "+"), edge("b", "c", "-"), edge("a", "c", "mixed")],
    }
    fresh = {
        "theta": [0.3],
        "loss": 0.75,
        "issues": [],
        "edges": [edge("a", "b", "-"), edge("b", "c", "zero"), edge("a", "c", "+")],
    }
    diag = {
        "recheck": 2,
        "from": "restart/0",
        "added": {"local": 4, "rollout": 12, "unstable": 1, "audits": 4},
        "continue": {"stages": stages, "candidates": []},
        "restart": {"stages": alt, "candidates": [{"fit": fresh}]},
    }
    total = {k: v + diag["added"][k] for k, v in w.items()}
    receipt = {"result": fresh | {"work": total}, "diagnostic": diag, "physical": "abc"}
    paired = report.row(old, receipt)
    assert paired["inactive"] == [["b", "c"]] and paired["opposite"] == [["a", "b"]]
    gain = report.row(old | {"issues": ["old failure"]}, receipt)
    assert gain["before"] is None and gain["relative_reduction"] is None
    counts = report.aggregate([paired, gain])
    assert counts["originally_qualified"] == counts["newly_qualified"] == 1
    assert (
        counts["finally_qualified"] == 2 and counts["median_relative_reduction"] == 0.25
    )
    assert counts["at_least_ten_percent"] == counts["relative_denominator"] == 1
    assert counts["cost"]["added"]["rollout"] == 24
    assert counts["paired_any_reversed"] == counts["paired_any_inactive"] == 1
    assert report.aggregate([])["median_relative_reduction"] is None
    assert set(counts["cost"]["added"]) == run.recovery.ZERO.keys()
