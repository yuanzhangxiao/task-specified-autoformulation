"""Canonical training order must be independent of arbitrary event labels."""

from copy import deepcopy

import pytest

from scripts.cross_response import controls, order_control
from scripts.graph_release import example, release


def test_arbitrary_permutation_renaming_duplicates_and_matching_inputs():
    _, rows, _ = controls.fixture(0.0)
    rows += [
        dict(deepcopy(rows[0]), trajectory_id="train_70"),
        dict(deepcopy(rows[0]), trajectory_id="train_71"),
    ]
    rows[-1]["targets"]["indicator"][9] += 0.1
    orig = deepcopy(rows)
    p = "Public trial"
    expected, lookup = order_control.arrange(p, rows)
    assert rows == orig
    other = [
        dict(reversed(list(r.items())), trajectory_id=f"train_{i}")
        for i, r in enumerate(reversed(rows))
    ]
    restored, new = order_control.arrange(p, other)
    assert restored == expected and new != lookup and len(restored) == len(rows)
    assert set(lookup.values()) == {r["trajectory_id"] for r in rows}
    assert {lookup[r["trajectory_id"]] for r in expected} == set(lookup.values())
    with pytest.raises(ValueError, match="refers"):
        order_control.arrange("Use train_70 alone", rows)
    with pytest.raises(ValueError):
        order_control.arrange(p, [*rows, dict(rows[1], trajectory_id="validation_73")])


def test_standalone_preparation_is_separate_and_reproducible(tmp_path):
    original = tmp_path / "data"
    example.make(original)
    src = original / "public"
    report = tmp_path / "comparison"
    p = release.packet(src)
    result = order_control.fit(report, src)
    assert result == order_control.fit(report, src)
    assert result["action"] == "no_compatible_editor"
    assert release.packet(src) == p
    with pytest.raises(ValueError, match="separate"):
        order_control.fit(src / "derived", src)
    (report / "public" / "train.json").write_text("{}")
    with pytest.raises(ValueError, match="Inconsistent"):
        order_control.fit(report, src)
