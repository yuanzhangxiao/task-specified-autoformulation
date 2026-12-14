"""Check time, roster and sign conventions in the D-33 training plots."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import report_double_peak as chart


def _fixture():
    time = chart.TIME.tolist()
    y = np.interp(time, [0, 35, 42, 111, 300], [26.0, 75.0, 74.68, 96.0, 24.0])
    rows = [
        {
            "trajectory_id": key,
            "time": time,
            "observed": {"I": y.tolist()},
            "predicted": {"I": (y + 3).tolist()},
        }
        for key in sorted(chart.ROSTER)
    ]
    return {"Model B": deepcopy(rows), "D-33": rows, "Model A": deepcopy(rows)}


def test_render_training_panels(tmp_path):
    pytest.importorskip("matplotlib")
    data = _fixture()
    data["Model B"].reverse()
    series = chart.panels(data)["train_001"]
    assert list(series) == ["Observed", "D-33", "Model A", "Model B"]
    assert chart._landmarks(series) == [35, 42, 111]
    chart.render(data, tmp_path)
    for name in ("meals", "dips", "schedules"):
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_reject_changed_clock_readings_and_roster():
    for bad in (
        {"time": [1, 2]},
        {"trajectory_id": "val_001"},
        {"observed": {"I": [0] * 301}},
        {"predicted": {"I": [float("nan")] * 301}},
    ):
        data = _fixture()
        data["Model A"][0].update(bad)
        with pytest.raises(ValueError):
            chart.panels(data)
    with pytest.raises(ValueError, match="D-33"):
        chart.panels({"D-33": []})
    with pytest.raises(ValueError, match="peak pair"):
        chart._landmarks({"Observed": np.arange(301)})


def test_show_other_outputs_only_on_the_same_observations(tmp_path):
    pytest.importorskip("matplotlib")
    data = _fixture()
    for rows in data.values():
        for r in rows:
            for kind in ("observed", "predicted"):
                r[kind].update(Gp=r[kind]["I"], U=r[kind]["I"])
    path = tmp_path / "outputs.png"
    chart.targets(data, path)
    assert path.stat().st_size > 0
    data["Model A"][0]["observed"]["U"] = [0.0] * 301
    with pytest.raises(ValueError, match="Different target"):
        chart.targets(data, path)
