"""Keep absolute peak timing separate from the matched insulin difference."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_peak_recovery as report


def _write(root, *, on="train_015", end=300):
    series = {
        "time": [0, 44, 86, 101, end],
        "observed_off": [25, 110, 280, 301, 25],
        "predicted_off": [25, 115, 315, 299, 30],
        "observed_on": [25, 126, 277, 297, 25],
        "predicted_on": [25, 130, 313, 296, 30],
        "conditional": [99] * 5,
    }
    pair = {"on": on, "off": "train_003", "series": series}
    case = {"arms": {"continued": {"metrics": {"pairs": [pair]}}}}
    sealed_write(root / "summary.json", {"results": {report.CASE: case}})


def test_two_different_timing_measurements(tmp_path):
    _write(tmp_path)
    t, levels, delta = report._signals(tmp_path)
    assert t[levels.argmax(axis=1)].tolist() == [101, 86]
    assert t[delta.argmax(axis=1)].tolist() == [44, 44]
    np.testing.assert_array_equal(delta, [[0, 16, -3, -4, 0], [0, 15, -2, -3, 0]])
    pytest.importorskip("matplotlib")
    assert report.render(tmp_path).read_bytes().startswith(b"\x89PNG")


def test_reject_unverified_or_misaligned_inputs(tmp_path):
    _write(tmp_path, on="val_000")
    with pytest.raises(ValueError, match="Unexpected fitting events"):
        report._signals(tmp_path)
    _write(tmp_path / "grid", end=44)
    with pytest.raises(ValueError, match="aligned"):
        report._signals(tmp_path / "grid")
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        report._signals(tmp_path)
