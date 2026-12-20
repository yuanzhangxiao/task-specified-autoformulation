"""Information bounds on sampled causal predictors, including unbalanced clocks."""

import pytest

from scripts.phase_c_run import frontier
from tests.test_graph_release_contrasts import _events
from tests.test_history_certificate import _row
from tests.test_phase_c_run_cohort import packet


def test_past_is_needed_and_future_auxiliary_changes_cannot_help():
    rows = _events()
    rows[1]["targets"]["y"][1] = 8
    for i, r in enumerate(rows):
        r["auxiliaries"] = {"w": [0, 0, 0, i]}
    first = frontier.bound(rows, {"y": 1})
    drop = frontier.bound(rows, {"y": 1}, "u")
    now = frontier.bound(rows, {"y": 1}, "u", current=True)
    assert first["nmse_floor"] == 0
    assert now["max_sd_floor"] == 1
    assert drop["max_sd_floor"] == 4
    assert drop["nmse_floor"] == pytest.approx((16 + 1) / 3)
    assert now["nmse_floor"] == pytest.approx(1 / 3)
    assert drop["per_target"]["y"]["example"]["time"] == 1
    with pytest.raises(ValueError):
        frontier.groups(rows, "z")


def test_same_prefix_different_lengths_and_starts():
    rows = [_row(0, [0, 1], [0, 3]), _row(1, [0, 1, 2], [0, 0, 8])]
    # At t=1 the shared minimizer is 2 because the first row has twice the weight.
    assert frontier.bound(rows, {"y": 1})["nmse_floor"] == pytest.approx(1.5)
    rows[1]["targets"]["y"][0] = 0.1
    assert frontier.groups(rows, "u") == []
    assert frontier.bound(rows, {"y": 0})["nmse_floor"] is None


def test_equal_inputs_allow_no_mechanism_claim():
    rows = _events()
    rows[1]["inputs"]["u"] = rows[0]["inputs"]["u"]
    info = frontier.assess(rows)
    assert info["available"] == info["inputs"]["u"]["omitted"]
    assert info["available"]["max_sd_floor"] > 0


def test_complete_portable_frontier(tmp_path):
    path = packet(tmp_path / "public")
    dest = tmp_path / "evidence"
    a = frontier.run(dest, [path])
    assert a == frontier.run(dest, [path])
    assert (dest / "FLOORS.csv").exists()
