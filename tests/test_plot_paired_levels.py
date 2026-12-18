"""Training-only paired curves require aligned observations and all four fits."""

import csv

import numpy as np
import pytest

from scripts import plot_paired_levels as plot


def _rows():
    return [
        ["event", "minute", "target", "observed", *plot.STARTS],
        *[
            [event, t, "I", t + i, *(t + i + 2 + j for j in range(4))]
            for t in reversed(plot.MINUTES)
            for i, event in enumerate(plot.EVENTS)
        ],
    ]


def _write(tmp_path, rows):
    source = tmp_path / "absolute.csv"
    with source.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    return source


def test_consistent_levels_and_outputs(tmp_path):
    rows = _rows()
    rows.append(["train_003", 60, "Gp", 1, 2, 3, 4, 5])
    source = _write(tmp_path, rows)
    pair = plot.read_pair(source)
    assert pair.shape == (2, 271, 5)
    np.testing.assert_array_equal(pair[0, 30], [60, 62, 63, 64, 65])
    np.testing.assert_array_equal(pair[1] - pair[0], np.ones((271, 5)))
    plot.render(source, tmp_path)
    assert (tmp_path / "cancellation.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "cancellation.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize(
    "case", ["duplicate", "nonfinite", "missing", "grid", "header", "split"]
)
def test_bad_receipt_rejected_before_writing(tmp_path, case):
    rows = _rows()
    if case == "duplicate":
        rows.append(rows[1])
    elif case == "nonfinite":
        rows[1][-1] = "inf"
    elif case == "missing":
        rows.pop()
    elif case == "grid":
        rows[1][1] = 44.5
    elif case == "header":
        rows[0][-1] = rows[0][-2]
    else:
        rows.append(["val_003", 60, "I", 1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        plot.render(_write(tmp_path, rows), tmp_path / "report")
    assert not (tmp_path / "report").exists()
