"""The offline review must correspond exactly to frozen training predictions."""

import csv
import json
from zipfile import ZipFile

import pytest

from scripts.phase_c_run import portable, report, sheets, suite
from tests.test_phase_c_run_suite import small


def test_report(tmp_path):
    pytest.importorskip("casadi")
    packet = tmp_path / "controlled"
    rows = small(packet)
    folder = tmp_path / "assembly"
    decision = suite.run(folder, [packet])
    report.main(["--root", str(folder), str(packet)])
    path = folder / "REPORT.html"
    text = path.read_text()
    data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert data["id"] == decision["artifact_sha256"]
    assert data["summary"] == decision["summary"]
    example = data["cases"][0]
    assert example["chosen"] == example["prior"] == "original"
    assert "u" in example["bounds"]["inputs"]
    assert example["curves"][0]["obs"] == rows[0]["targets"]
    with (folder / "EVENTS.csv").open() as f:
        events = list(csv.DictReader(f))
    assert len(events) == len(rows)
    assert float(events[1]["nmse"]) < 1e-7
    assert report.report(folder, [packet]).read_text() == text
    result = portable.run(folder, [packet])
    assert result["forecasts"] == len(rows)
    assert result["models"] == len(example["order"])
    path = folder / "portable" / "MODELS.zip"
    archive = path.read_bytes()
    with ZipFile(path) as z:
        assert "manifest.json" in z.namelist()
        assert not any(x.endswith("train.json") for x in z.namelist())
    assert portable.run(folder, [packet]) == result
    assert archive == path.read_bytes()
    key = result["tasks"]["controlled"]["public"]
    file = folder / "delivery" / key / "models/original.json"
    file.write_text("{}")
    with pytest.raises(ValueError):
        suite.check(folder, [packet])


def test_template_text_is_inert_and_strict():
    marker = "</script><script>alert(1)</script>"
    assert marker not in report.render({"value": marker})
    with pytest.raises(ValueError):
        report.render({"value": float("nan")})
    assert sheets.cell(" =x") == "' =x"
    assert sheets.cell(-1.1) == -1.1


def test_revisit_tracks_even_features_that_are_no_longer_flagged():
    points = [
        {
            "trajectory_id": "e",
            "target": "y",
            "index": i,
            "kind": "peak",
            "time": t,
            "observed": 2.0,
            "predicted": 3.0,
            "floor": 0.25,
        }
        for i, t in enumerate([5, 8, 12])
    ]
    history = {"original": {"features": {"repeated": points}}}
    curves = [
        {
            "id": "e",
            "t": [5, 8, 12],
            "method": "candidate",
            "obs": {"y": [2.0, 2.0, 2.0]},
            "fit": {
                "original": {"y": [3.0, 3.0, 3.0]},
                "candidate": {"y": [1.75, 2.6, 4.0]},
            },
        }
    ]
    assert not report.revisit("original", history, curves)
    assert not report.revisit("warning", {}, curves)
    seen = report.revisit("warning", history, curves)
    assert [s["within"] for s in seen] == [True, False, False]
    assert [s["change_in_absolute_error"] for s in seen] == pytest.approx(
        [-0.75, -0.4, 1.0]
    )
    curves[0]["t"][1] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        report.revisit("warning", history, curves)
