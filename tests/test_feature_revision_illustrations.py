"""Plots should identify the unique scored fold, even after shuffling events."""

from copy import deepcopy

import pytest

from scripts.feature_revision import illustrations as pics


def test_requires_unique_output_and_window(tmp_path):
    x = {
        "ids": ["b", "a"],
        "targets": ["height"],
        "arms": {"new": {"id": "pick"}},
        "data": {
            "incumbent": {"curves": {"height": [[0, 0, 1], [0, 1, 0]]}},
            "pick": {"curves": {"height": [[0, 0, 2], [0, 2, 0]]}},
        },
    }
    rows = {"a": {"t": [0, 1, 2], "y": {"height": [0, 3, 0]}}}
    trials = {"fold": x}
    data = {
        "packets": {"v": {"rows": rows}},
        "phases": {"omitted": {"cases": {"v": trials}}},
    }
    series = pics.series(data, "omitted", "new", "v", "a", "height")
    assert series[:, 1].tolist() == [1, 3, 1, 2]
    trials["other"] = deepcopy(x)
    with pytest.raises(ValueError, match="one scored"):
        pics.series(data, "omitted", "new", "v", "a", "height")
    labels = ("Small example", "A removed schedule", "time", "signal")
    w = [pics.Window("rise", 0, 1), pics.Window("fall", 1, 2)]
    figure = tmp_path / "comparison.png"
    with pytest.raises(ValueError, match="two zoom"):
        pics.render(series, *labels, w[:1], figure)
    pics.render(series, *labels, w, figure)
    assert figure.read_bytes().startswith(b"\x89PNG\r\n")
