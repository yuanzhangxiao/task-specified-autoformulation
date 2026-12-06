"""Verify forecast replay and the training-only reporting boundary."""

import numpy as np
import pytest

from scripts.report_contrast_guided_revision import (
    errors_by_input_direction,
    forecast_frames,
    replay_panel,
)


def test_event_replay_uses_reference_scale_and_fails_if_saved_score_differs():
    frames = [
        {
            "id": "train_000",
            "observed": [1.0, 2.0],
            "predictions": {"scalar": np.array([1.0, 4.0])},
        }
    ]
    panel = {"events": {"train_000": {"nmse": 0.5}}}
    assert replay_panel(frames, "scalar", 2.0, panel) == {"train_000": 0.5}
    with pytest.raises(ValueError, match="disagrees"):
        replay_panel(frames, "scalar", 1.0, panel)


def test_report_refuses_nontraining_ids_before_reading_values():
    with pytest.raises(ValueError, match="training"):
        forecast_frames({}, {}, ["val_000"], "T")


def test_warming_and_cooling_errors_can_disagree_with_an_event_average():
    frame = {
        "id": "train_001",
        "observed": [0, 0, 0, 0],
        "predictions": {"scalar": [9, 3, 2, 3], "edit": [9, 1, 4, 1]},
    }
    assert errors_by_input_direction(frame, [4, 3, 5, 3], 4) == [
        ["train_001", "below", 2, "3", "1"],
        ["train_001", "above", 1, "2", "4"],
    ]
    assert not errors_by_input_direction(frame, [4, 4, 3, 2], 4)
