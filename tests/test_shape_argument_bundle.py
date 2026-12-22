"""The portable display must not silently change a trial, event or reported loss."""

import numpy as np
import pytest

from scripts.open_expansion import report as portable
from scripts.shape_arguments import bundle, diagnostics, report


def test_portable_trial_keys_and_forecast_alignment():
    row = {"status": "ok", "nmse": 0.25, "events": [0.25, 0.25]}
    item = {
        "links": {"0": {"a": "p0"}},
        "draws": {"0": {"scores": {"a": row}}},
        "scale": 2,
    }
    arrays = {"observed": np.array([[0, 1], [2, 4]]), "p0": np.array([[0, 2], [2, 3]])}
    records = bundle.event_rows("xx", item, arrays)
    assert len(records) == 2 and records[0]["nmse"] == 0.25
    arrays["p0"][0, 0] = 8
    with pytest.raises(ValueError, match="initial"):
        bundle.event_rows("xx", item, arrays)
    arrays["p0"][0, 0] = 0
    row["events"][0] = 0.5
    with pytest.raises(AssertionError):
        bundle.event_rows("xx", item, arrays)


def test_source_match_and_practical_margin():
    assert diagnostics.equivalent_outer(["C*arctan(T)"], "atan(T)")
    assert not diagnostics.equivalent_outer(["sin(C*T)", "invalid"], "sin(T)")
    scores = [(1e-5, 1e-4), (0.1, 1), (3.0, 2.0), (0.1, 0.1)]
    rows = {
        j: {"scores": {"lm_shape": {"nmse": a}, "lm_fixed": {"nmse": b}}}
        for j, (a, b) in enumerate(scores)
    }
    assert diagnostics.paired_public(rows) == {
        "strict": [2, 1, 1],
        "practical": [1, 2, 1],
    }


def test_archive_and_untrusted_response(tmp_path, monkeypatch):
    template = tmp_path / "example.html"
    template.write_text('<script type="application/json"><!--DATA--></script>')
    monkeypatch.setattr(report, "TEMPLATE", template)
    html = report.render({"question": "</script><img src=x>"})
    assert html.count(b"</script>") == 1 and b"<img" not in html
    path = tmp_path / "x.zip"
    body = {"REPORT.html": html}
    check = {"MANIFEST.sha256": portable.checks(body)}
    path.write_bytes(portable.archive(body | check))
    assert report.read(path) == body
    path.write_bytes(portable.archive({"REPORT.html": b""} | check))
    with pytest.raises(ValueError, match="checksum"):
        report.read(path)
    template.write_text("no placeholder")
    with pytest.raises(ValueError, match="placeholder"):
        report.render({})


def test_per_event_transfer_errors_and_example_are_checked():
    live = {
        "target": "level",
        "scores": {"rule": {"nmse": 0.0}},
        "equations": {"rule": {"equations": {"level": "driver"}}},
        "events": [
            {"id": "still", "observed": [1, 1], "rule": [1, 1]},
            {"id": "rise", "observed": [1, 4], "rule": [1, 4]},
        ],
    }
    data = {"cases": {"example": live}}
    live["events"][1]["rule"][0] = 2
    with pytest.raises(ValueError, match="start"):
        report._public(data)
    live["events"][1]["rule"][0] = 1
    display = report._public(data)["cases"]["example"]
    assert display["scores"]["rule"]["events"] == [0.0, 0.0]
    assert display["example"] == 1
