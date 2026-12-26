"""Only comparable histories support a sustained-intervention test."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.controlled_recovery import design
from tests.test_feedback_paths_campaign import brief


def event():
    return {
        "time": list(range(9)),
        "targets": {"position": [3, 3, 4, 6, 5, 4, 4, 3, 3]},
        "inputs": {"drive": [4, 4, 5, 6, 6, 6, 6, 4, 4]},
        "auxiliaries": {"load": [1] * 9},
    }


def test_sustained_move_with_later_changes():
    raw = event()
    raw["auxiliaries"]["load"][-1] = 8
    a = design.event(brief(), raw)
    assert design.first_move(1, a, "drive") == (design.Step(1, 1, 3, 6, 2.0), "")
    other = deepcopy(raw)
    other["inputs"]["drive"] = [4] * 7 + [3, 4]
    other["time"][-1] = 10
    b = design.event(brief(), other)
    assert design.matches(a, b, "drive", 6)
    assert not design.matches(a, b, "drive", 7)
    renamed = deepcopy(other)
    renamed["external_inputs"] = renamed.pop("inputs")
    renamed["fixed_covariates"] = {}
    assert design.matches(a, design.event(brief(), renamed), "drive", 6)
    assert not design.matches(a, replace(b, fixed={"initial": 1.0}), "drive", 6)


@pytest.mark.parametrize(
    ("drive", "reason"),
    [
        ([3] * 9, "constant"),
        (list(range(9)), "no_plateau"),
        ([0, 1, 2, 3, 2, 2, 2, 2, 2], "nonmonotone"),
        ([0, 1, 1, 2, 2, 2, 2, 2, 2], "short_plateau"),
    ],
)
def test_no_cherry_picking_a_later_move(drive, reason):
    raw = event()
    raw["inputs"]["drive"] = drive
    assert design.first_move(0, design.event(brief(), raw), "drive") == (None, reason)


def test_too_short_in_time_or_otherwise_confounded():
    raw = event()
    raw["time"][-1] = 100
    assert (
        design.first_move(0, design.event(brief(), raw), "drive")[1] == "short_plateau"
    )
    raw = event()
    raw["auxiliaries"]["load"][5] = 0
    assert (
        design.first_move(0, design.event(brief(), raw), "drive")[1]
        == "concurrent_change"
    )


def test_invalid_inputs_and_changed_starts_fail_closed():
    raw = event()
    e = design.event(brief(), raw)
    with pytest.raises(ValueError, match="measured start"):
        design.forecast(e, {"position": [0] * 9})
    for update in (
        {"split": "other"},
        {"time": [0] * 9},
        {"targets": {"position": [0] * 8}},
        {"targets": {"position": [np.inf] * 9}},
        {"inputs": {}},
        {"external_inputs": {}},
        {"fixed_covariates": {"unavailable": 0}},
    ):
        with pytest.raises(ValueError):
            design.event(brief(), raw | update)
