"""Keep the visual comparison tied to matched fitting events."""

import pytest

from scripts.report_multifeature_refit import _panels, render


def _case():
    events = {
        f"train_{i}": {"group_id": f"{dose}g", "meal_g": dose, "meal_onset_min": 0}
        for i, dose in enumerate((30, 60, 90, 150))
    }
    curves = {
        name: {
            k: {
                "time": [0, 90, 300],
                "observed": {"I": [5, 50, 10]},
                "predicted": {"I": [5, 42, 11]},
            }
            for k in events
        }
        for name in ("Original", "Timing", "Refitted", "With curvature")
    }
    return curves, events


def test_unshifted_full_training_replays(tmp_path):
    pytest.importorskip("matplotlib")
    curves, events = _case()
    events["train_shift"] = dict(events["train_2"], meal_onset_min=60)
    result = tmp_path / "comparison.png"
    render(curves, events, result)
    assert result.read_bytes().startswith(b"\x89PNG")


def test_mismatched_readings_and_nontraining_rows_rejected():
    curves, events = _case()
    curves["Timing"]["train_0"]["observed"]["I"][1] = 45
    with pytest.raises(ValueError, match="measurements"):
        _panels(curves, events)
    events["other"] = events.pop("train_0")
    with pytest.raises(ValueError, match="training event"):
        _panels(curves, events)
