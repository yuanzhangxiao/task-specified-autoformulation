"""Failure and success controls for the paired training comparison."""

import json
from copy import deepcopy

import pytest

from autoformalism.research.selective_admission import Replay, decide


def _terminal(start: int, edited: bool) -> Replay:
    initial = {"a": -float(start)}
    if edited:
        initial["gain"] = 0.0
    return Replay(
        start=start,
        initial=initial,
        budget=100,
        calls=37 + start,
        replayed=True,
        terminal_matches=True,
        mechanism_ok=True,
        guards_ok=True,
        confirmed=True,
        losses={
            "target": (0.50 if edited else 0.75) + start * 0.01,
            "level": 0.125 if edited else 0.25,
            "late": 0.0625 if edited else 0.0625 * (2 - start),
        },
    )


@pytest.fixture
def trial():
    return {
        "incumbent": {"target": 1.0, "level": 0.125, "late": 0.25},
        "control": [_terminal(i, False) for i in (0, 1)],
        "challenger": [_terminal(i, True) for i in (1, 0)],
        "objective": "target",
        "allowances": {"level": 0.0, "late": 0.0625},
        "minimum_gain": 0.10,
    }


def _withheld(trial):
    result = decide(**trial)
    assert result["status"] == "keep_incumbent"
    assert result["change_locked_decision"] is False
    assert result["reasons"]
    json.dumps(result, allow_nan=False)
    return result


def test_worst_replay_against_best_comparators_per_measurement(trial):
    original = deepcopy(trial)
    result = decide(**trial)
    assert trial == original
    assert result["status"] == "challenger_supported"
    assert result["change_locked_decision"] is False
    assert not result["reasons"] and not result["violations"]
    assert result["gain_over_incumbent"] == pytest.approx(0.49)
    assert result["gain_over_control"] == pytest.approx(0.24)
    assert result["margins"] == pytest.approx(
        {"target": 0.14, "level": 0.0, "late": 0.0625}
    )
    assert result["margins_over_control"]["level"] == 0.125
    assert result["margins_over_incumbent"]["late"] == 0.25
    trial["control"].reverse()
    trial["challenger"].reverse()
    assert decide(**trial) == result


def test_local_regressions_cannot_hide_in_an_average(trial):
    trial["challenger"][1]["losses"].update(level=0.126, late=0.125)
    assert _withheld(trial)["violations"] == ["level"]
    trial["challenger"][0]["losses"]["late"] = 0.12501
    assert _withheld(trial)["violations"] == ["late", "level"]


def test_gain_must_strictly_beat_both_references(trial):
    trial["incumbent"]["target"] = 0.59
    assert _withheld(trial)["reasons"] == ["insufficient_objective_gain"]
    trial["incumbent"]["target"] = 1
    trial["minimum_gain"] = 0.75 - 0.51
    assert _withheld(trial)["margins"]["target"] == 0


@pytest.mark.parametrize("arm", ["control", "challenger"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("start", False),
        ("initial", {"a": float("nan")}),
        ("confirmed", 1),
        ("guards_ok", False),
        ("mechanism_ok", False),
        ("terminal_matches", False),
        ("replayed", False),
        ("calls", 0),
        ("calls", 101),
        ("budget", 101),
        ("losses", {"target": 0.1}),
    ],
)
def test_unresolved_replay_withholds_support(trial, arm, field, value):
    trial[arm][0][field] = value
    _withheld(trial)


@pytest.mark.parametrize("arm", ["control", "challenger"])
def test_both_starts_required_and_must_agree(trial, arm):
    first, second = trial[arm]
    _withheld(trial | {arm: [first]})
    _withheld(trial | {arm: [first, first]})
    _withheld(trial | {arm: [first, second | {"initial": first["initial"]}]})
    first["losses"]["target"] *= 1.1
    assert f"{arm}/start_disagreement" in _withheld(trial)["reasons"]


@pytest.mark.parametrize("extra", [{}, {"gain": 0.0, "x": 1}, {"gain": 0, "a": 0.1}])
def test_same_coordinates_and_one_new_gain(trial, extra):
    for row in trial["challenger"]:
        row["initial"] = {"a": -float(row["start"])} | extra
    _withheld(trial)


@pytest.mark.parametrize("value", [True, None, -1, float("inf"), float("nan"), "0"])
def test_invalid_losses_and_tolerances(trial, value):
    for field in ("incumbent", "allowances"):
        _withheld(trial | {field: trial[field] | {"level": value}})
    _withheld(trial | {"minimum_gain": value})
    trial["control"][1]["losses"]["level"] = value
    _withheld(trial)


def test_allowances_and_rows_must_match_predeclared_keys(trial):
    _withheld(trial | {"objective": "absent"})
    _withheld(trial | {"allowances": {"level": 0.0}})
    _withheld(trial | {"allowances": trial["allowances"] | {"absent": 0.0}})
    trial["control"][1]["losses"]["replaced"] = trial["control"][1]["losses"].pop(
        "late"
    )
    _withheld(trial)
