"""Training-only breadth and shape controls within one fixed model family."""

import hashlib
from copy import deepcopy

import pytest

from autoformalism.research.memory_shape_shortlist import shortlist_profiles


def panel(nmse, flags):
    return {
        "events": {
            "train_000": {
                "nmse": nmse,
                "features": dict(zip(("a", "b", "c", "d"), flags, strict=True)),
            }
        }
    }


def cell(name, loss, flags, *, turns=True, rate=1.0, model=None):
    return {
        "id": name,
        "feedback": rate,
        "decay": 1.0,
        "train_nmse": loss,
        "model_sha256": hashlib.sha256((model or name).encode()).hexdigest(),
        "turns_reproduced": turns,
        "fitting": panel(loss, flags),
    }


PARENT = panel(0.1, [True, True, False, False])


def test_preserves_winner_and_trades_turns_shape_count_and_parent_passes():
    all_missed = [False] * 4
    rows = [
        cell("cheap2", 0.013, all_missed, turns=False),
        cell("protect", 0.05, [True, True, False, False]),
        cell("single", 0.01, all_missed, turns=False),
        cell("loses_turn", 0.02, [True] * 4, turns=False),
        cell("shape", 0.04, [False, True, True, True]),
        cell("cheap1", 0.012, all_missed, turns=False),
        cell("dominated", 0.08, [False, True, True, True]),
    ]
    result = shortlist_profiles(rows, PARENT)
    assert result["single"] == ["single"]
    assert result["loss_only"] == ["single", "cheap1", "cheap2"]
    assert result["shape"] == ["single", "shape", "protect"]
    assert result["frontier"] == ["single", "loses_turn", "shape", "protect"]
    assert result["metrics"]["shape"]["lost_parent_checks"] == 1
    assert result["metrics"]["protect"]["lost_parent_checks"] == 0
    assert result["counts"]["nominated_per_policy"] == 3
    assert shortlist_profiles(list(reversed(rows)), PARENT) == result


def test_fitting_dominance_is_a_ranking_rule_not_a_minimum_fill():
    flags = [True, True, True, False]
    rows = [cell("winner", 0.04, flags), cell("dominated", 0.05, flags)]
    s = shortlist_profiles(rows, PARENT)
    assert s["frontier"] == s["shape"] == s["loss_only"] == ["winner"]
    assert s["counts"]["distinct_models"] == 2


def test_exact_loss_tie_keeps_earliest_rate_even_when_its_shapes_are_worse():
    flags = [True] * 4
    rows = [
        cell("later", 0.04, flags, rate=-1),
        cell("first", 0.04, [False] * 4, rate=-2),
        cell("alias", 0.04, flags, rate=1, model="later"),
        cell("equal_score_distinct_vector", 0.04, flags, rate=2),
    ]
    result = shortlist_profiles(rows, PARENT)
    assert result["aliases"]["later"] == ["later", "alias"]
    assert result["frontier"] == ["later", "equal_score_distinct_vector"]
    assert result["shape"] == ["first", *result["frontier"]]
    assert result["single"] == ["first"]
    assert result["counts"]["distinct_models"] == 3


def test_no_cell_and_one_slot_and_unknown_feature():
    empty = shortlist_profiles([], PARENT)
    assert empty["shape"] == empty["loss_only"] == empty["single"] == []
    parent = panel(0.04, [None, True, False, True])
    rows = [
        cell("one", 0.01, [None, False, False, False], turns=False),
        cell("two", 0.02, [None, True, True, True]),
    ]
    result = shortlist_profiles(rows, parent, limit=1)
    assert result["shape"] == result["loss_only"] == ["one"]
    assert result["metrics"]["one"]["failed_shape_checks"] == 3
    assert result["metrics"]["one"]["lost_parent_checks"] == 2


def test_only_fitting_events_can_affect_the_shortlist():
    rows = [cell("first", 0.05, [True] * 4)]
    expected = shortlist_profiles(rows, PARENT)
    rows[0].update(selection=object(), confirmation=None, validation="unreadable")
    assert shortlist_profiles(rows, PARENT | {"confirmation": object()}) == expected


@pytest.mark.parametrize(
    ("label", "value", "message"),
    [
        ("id", "", "profile IDs"),
        ("model_sha256", "incomplete", "SHA-256"),
        ("turns_reproduced", 1, "turn verdict"),
        ("train_nmse", 0.4, "differs"),
        ("feedback", float("nan"), "finite"),
        ("decay", 0, "rate"),
        ("fitting", {"events": {}}, "event panel"),
        ("fitting", {"events": {"val_000": {}}}, "event panel"),
        ("fitting", {"events": {"train_000": {"error": "overflow"}}}, "complete"),
        ("fitting", panel(0.1, [True, None, True, True]), "applicability"),
        ("fitting", panel(0.1, [True, False, True, "true"]), "Feature values"),
    ],
)
def test_rejects_incomplete_or_inconsistent_endpoint(label, value, message):
    row = cell("one", 0.1, [True] * 4)
    row[label] = value
    with pytest.raises(ValueError, match=message):
        shortlist_profiles([row], PARENT)


def test_rejects_unregistered_breadth_bad_parent_and_inconsistent_aliases():
    row = cell("one", 0.05, [True] * 4)
    with pytest.raises(ValueError, match="limit"):
        shortlist_profiles([row], PARENT, limit=4)
    with pytest.raises(ValueError, match="distinct"):
        shortlist_profiles([row, row], PARENT)
    other = deepcopy(row)
    other.update(id="two", turns_reproduced=False)
    with pytest.raises(ValueError, match="Identical model hashes"):
        shortlist_profiles([row, other], PARENT)
    with pytest.raises(ValueError, match="parent"):
        shortlist_profiles([row], {"events": {"test_000": {}}})
    with pytest.raises(ValueError, match="parent"):
        shortlist_profiles([row], {"events": {"train_000": {"error": "overflow"}}})
