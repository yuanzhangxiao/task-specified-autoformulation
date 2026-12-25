"""Distinct intermediate state versus the target's own persistence."""

import numpy as np
import pytest
from scipy.stats import norm

from scripts.graph_release import contrasts
from scripts.graph_release.topology import Fact
from scripts.pathway_assessment import crossing
from tests.test_history_certificate import _row


def pair():
    return [
        _row(0, [0] * 6, [0] * 6),
        _row(1, [0, 2, 0, 0, 0, 0], [0, 1, 2, 1, -4, 0]),
    ]


def test_distinct_state_required_and_robust_to_bounded_errors():
    data = pair()
    (w,) = crossing.bounded(data, {"y": np.nextafter(1.0, 0.0)})
    assert w.clause == {Fact("u", "y", "delayed_path")}
    assert w.radius == 1
    assert w.differences == (-2.0, 4.0)
    assert w.times == (2, 4)
    assert w.interval == (2, 5)
    assert not crossing.bounded(data, {"y": 1})


def test_current_command_return_does_not_imply_any_new_state():
    data = pair()
    data[1]["targets"]["y"] = [0, 1, 4, 2, 1, 0.5]
    assert any(
        Fact("u", "y", "memory") in x.clause for x in contrasts.bounded(data, {"y": 0})
    )
    assert not crossing.bounded(data, {"y": 0})


def test_rejoining_then_departing_again_does_not_count_as_crossing():
    data = pair()
    data[1]["inputs"]["u"][3] = -1
    assert not crossing.bounded(data, {"y": 0})


def test_cochanging_signals_give_a_disjunction_and_starts_block_inference():
    data = pair()
    for r in data:
        r["auxiliaries"] = {"v": r["inputs"]["u"].copy()}
    (w,) = crossing.bounded(data, {"y": 0})
    assert w.clause == {Fact(k, "y", "delayed_path") for k in ("u", "v")}
    data[1]["targets"]["y"][0] = 1
    assert not crossing.bounded(data, {"y": 0})


def test_known_errors_get_one_simultaneous_band_per_panel():
    r = crossing.simultaneous_errors(pair(), {"y": 0.5}, 0.025)
    assert 2 * 10 * norm.sf(r["y"] / 0.5) == pytest.approx(0.025)
    with pytest.raises(ValueError):
        crossing.simultaneous_errors(pair(), {"y": 0}, 0.025)
    with pytest.raises(ValueError):
        crossing.simultaneous_errors(pair(), {"y": 0.5}, 1)
