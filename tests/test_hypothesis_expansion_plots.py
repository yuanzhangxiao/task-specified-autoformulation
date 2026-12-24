"""Report input checks. Linked trials may share equations, never scores by fiat."""

import pytest

from scripts.hypothesis_expansion import report_extra as report


def test_shared_trajectory_requires_identical_samples():
    entry = {"eq": {"fitted": {"curves": [{"signal": [0.0, 1.0]}]}}}
    scores = {"eq": {"warnings": [], "nmse": 1.2}}
    block = {"events": [{"curves": {}}], "scores": {}}
    for _ in range(2):
        report.append_curves(block, scores, entry, "signal", {"eq"})
    assert block["events"][0]["curves"]["eq"] == [0.0, 1.0]
    with pytest.raises(ValueError, match="fit"):
        report.append_curves(block, {"eq": {"nmse": 0.5}}, entry, "signal", {"eq"})
    with pytest.raises(ValueError, match="Missing"):
        report.append_curves(block, scores, {}, "signal", {"eq"})
    block["events"][0]["curves"]["eq"][0] = 5.0
    with pytest.raises(ValueError, match="trajectory"):
        report.append_curves(block, scores, entry, "signal", {"eq"})


def test_failures_stay_in_comparison():
    block = {"events": [], "scores": {}}
    report.append_curves(
        block, {"eq": {"nmse": None, "warnings": ["failed"]}}, {}, "unrelated", {"eq"}
    )
    assert block["scores"]["eq"]["warnings"] == ["failed"]


def test_same_block_comparison_does_not_silently_drop_failures():
    rows = [
        {"seed": i, "mode": "alpha", "arm": arm, "source": "s", "either": n}
        for i, pair in enumerate([("higher", "lower"), ("higher", None), (None, None)])
        for arm, n in zip(["two", "competing"], pair, strict=True)
    ]
    panel = {
        "a": {
            "choices": rows,
            "val": {
                "higher": {"warnings": [], "nmse": 0.75},
                "lower": {"warnings": [], "nmse": 0.2},
            },
        }
    }
    assert report.head_to_head(panel, "s", "two") == {
        "lower": 1,
        "neither": 1,
        "only_other": 1,
    }
    rows.append(rows[0])
    with pytest.raises(ValueError, match="Duplicate"):
        report.head_to_head(panel, "s", "two")
    rows.pop()
    rows.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        report.head_to_head(panel, "s", "two")
