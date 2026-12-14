"""Require aligned training replays for D-33 memory comparisons."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.report_response_memory import _panels, render


def _case():
    events = {
        f"train_{i}": {"group_id": str(dose), "meal_g": dose, "meal_onset_min": 0}
        for i, dose in enumerate((30.000000000000004, 60, 90, 150))
    }
    time = np.arange(301)
    insulin = 20 + 40 * np.exp(-(((time - 95) / 40) ** 2))
    original = {
        key: {
            "time": time.tolist(),
            "observed": {"I": insulin.tolist()},
            "predicted": {"I": (insulin * 0.95).tolist()},
        }
        for key in events
    }
    return {"Original": original, "Gt": deepcopy(original)}, events


def test_plots_available_lags_in_fixed_order(tmp_path):
    pytest.importorskip("matplotlib")
    curves, events = _case()
    events["train_other"] = dict(events["train_2"], meal_onset_min=60)
    assert list(_panels(curves, events)[30]) == ["Observed", "Original", "Gt"]
    curves.update(autoM0=curves["Original"], Gp=curves["Original"])
    assert list(_panels(curves, events)[150]) == [
        "Observed",
        "Original",
        "Gp",
        "Gt",
        "autoM0",
    ]
    path = tmp_path / "comparison.png"
    render(curves, events, path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_rejects_unmatched_or_incomplete_comparisons():
    curves, events = _case()
    with pytest.raises(ValueError, match="known lag"):
        _panels({"Original": curves["Original"]}, events)
    with pytest.raises(ValueError, match="known lag"):
        _panels(curves | {"Other": curves["Original"]}, events)
    curves["Gt"]["train_1"]["observed"]["I"][30] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        _panels(curves, events)
    del curves["Gt"]["train_1"]
    with pytest.raises(ValueError, match="Missing Gt"):
        _panels(curves, events)
    events["other"] = events.pop("train_1")
    with pytest.raises(ValueError, match="training event"):
        _panels(curves, events)
