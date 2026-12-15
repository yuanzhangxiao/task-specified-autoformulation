"""Synthetic curves only. The two designated rows must be matched before drawing."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.plot_protected_readout import _matched, draw


def _curves():
    t = np.arange(301)
    data = {}
    for i, label in enumerate(("Original", "Square", "Protected refit", "GPT-OSS")):
        rows = []
        for n in (1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 15):
            y = 2 + (10 if n == 5 else 5) * np.exp(-(((t - 105) / 47) ** 2))
            p = y + 0.08 * (i + 1) * np.sin(t / 27 + i) * (1.5 if n == 5 else 1)
            rows.append(
                {
                    "trajectory_id": f"train_{n:03d}",
                    "time": t.tolist(),
                    "observed": {"U": y.tolist()},
                    "predicted": {"U": p.tolist()},
                }
            )
        data[label] = rows
    return data


def test_matched_replay_is_deterministic(tmp_path):
    pytest.importorskip("matplotlib")
    rows = _curves()
    before = deepcopy(rows)
    panels = _matched(rows)
    assert list(panels) == ["train_003", "train_005"]
    np.testing.assert_array_equal(
        panels["train_005"][2]["Square"], rows["Square"][3]["predicted"]["U"]
    )
    path = draw(rows, tmp_path)
    assert path.name == "D32-protected.png"
    first = path.read_bytes()
    assert first.startswith(b"\x89PNG")
    assert draw(rows, tmp_path).read_bytes() == first
    assert before == rows


def test_rejects_foreign_or_misaligned_events():
    data = _curves()
    data["Square"].reverse()
    with pytest.raises(ValueError, match="event order"):
        _matched(data)
    data["Original"][0]["trajectory_id"] = "validation_001"
    with pytest.raises(ValueError, match="training events"):
        _matched(data)


def test_different_ground_truth_and_nonfinite_prediction():
    data = _curves()
    data["Square"][2]["observed"]["U"][10] += 1
    with pytest.raises(ValueError, match="Different observations"):
        _matched(data)
    data["Original"][2]["predicted"]["U"][71] = float("nan")
    with pytest.raises(ValueError, match="Invalid disposal"):
        _matched(data)
