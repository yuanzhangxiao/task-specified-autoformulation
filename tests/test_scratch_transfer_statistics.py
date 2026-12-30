"""Analytic tests of the independent scorer. All values below are synthetic."""

import pytest

from scripts.scratch_transfer import registry
from scripts.scratch_transfer import statistics as s


def panel(a=1, b=2):
    truth, guesses = {}, {}
    for i in range(4):
        u, v = divmod(i, 2)
        truth[str(i)] = {"time": [0, 1, 2], "targets": {"x": [0, 0, 0], "z": [2, 2, 2]}}
        guesses[str(i)] = {
            "curve": {
                "time": [0, 1, 2],
                "targets": {"x": [0, a * u, a * u], "z": [2, 2 + b * v, 2 + b * v]},
                "fallback": False,
            },
            "supported": False,
        }
    return truth, guesses


def test_training_weights_and_crossed_pairs():
    scales = s.variance([{"targets": {"x": [-1, 1], "z": [2, 6]}}])
    assert scales == {"x": 1, "z": 4}
    row = s.score(scales, *panel())
    assert row["nmse"] == 0.5
    assert row["effects"]["A"]["nmse"] == row["effects"]["B"]["nmse"] == 0.5
    assert row["effects"]["A"]["pairs"]["0-2"] == {"x": 1, "z": 0}
    truth, guesses = panel()
    guesses["3"]["curve"]["targets"]["z"][0] = 0
    with pytest.raises(ValueError, match="start"):
        s.score(scales, truth, guesses)
    with pytest.raises(ValueError, match="constant"):
        s.variance([{"targets": {"z": [1, 1]}}])


def test_weight_errors_then_repetitions_then_cases():
    rows = {}
    scales = {"x": 1, "z": 4}
    for case in ["e", "d", "c"]:
        rows[case] = {}
        for key in registry.ARMS:
            a = {"successor.s0": -1, "successor.s1": 1, "successor.s2": 0}.get(key, 2)
            rows[case][key] = s.score(scales, *panel(a, 0))
    families = {"e": "v", "d": "v", "c": "w"}
    summary = s.summarize(rows, families)
    assert summary["policies"]["successor"]["mean"] == pytest.approx(1 / 6)
    assert summary["policies"]["frozen"]["mean"] == 1
    assert summary["comparisons"]["successor-frozen"]["nmse"]["counts"] == {"win": 3}
    assert s.family_summary({"e": 2, "d": 3, "c": -1}, families)["leave_out"] == {
        "w": 2.5,
        "v": -1,
    }
    del rows["e"]["frozen.s0"]
    with pytest.raises(ValueError, match="Incomplete"):
        s.summarize(rows, families)


def test_ties_and_both_thresholds():
    assert s.comparison(0, 1e-11)["outcome"] == "tie"
    assert s.comparison(0, 1e-4)["material"] == "small"
    assert s.comparison(0.97, 1)["material"] == "small"
    assert s.comparison(0.94, 1)["material"] == "gain"
    assert s.comparison(1.11, 1)["material"] == "harm"
