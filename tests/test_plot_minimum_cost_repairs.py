"""Headless training forecast plot and panel validation."""

import pytest
from PIL import Image

from scripts.plot_minimum_cost_repairs import render


def _panel(index):
    return {
        "id": f"train_{index:03d}",
        "time": [0, 1, 2],
        "observed": [10, 15, 12],
        "predictions": {"Parent": [10, 13, 13], "Repair 1": [10, 15, 12]},
    }


def test_renders_portfolio_with_separate_event_residuals(tmp_path):
    path = tmp_path / "output" / "forecasts.png"
    render(path, [_panel(i) for i in range(4)], "T", "K")
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.width > image.height >= 700


@pytest.mark.parametrize(
    "override,error",
    [
        ({"id": "test_000"}, "training event"),
        ({"time": [0, 1, 0]}, "increasing"),
        ({"predictions": {"Parent": [11, 11, 12]}}, "same model labels"),
        ({"observed": [10, 15, float("nan")]}, "finite"),
    ],
)
def test_rejects_incompatible_panel(tmp_path, override, error):
    path = tmp_path / "out.png"
    with pytest.raises(ValueError, match=error):
        render(path, [_panel(0), _panel(1) | override], "T", "")
    assert not path.exists()
