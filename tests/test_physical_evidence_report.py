import csv
import json
import re
from html.parser import HTMLParser

import numpy as np
import pytest

from scripts.physical_evidence import report


class _Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.content = ""
        self.inside = False

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if "id" in fields:
            self.ids.append(fields["id"])
        if "href" in fields:
            self.links.append(fields["href"])
        assert "src" not in fields
        self.inside = fields.get("id") == "payload"

    def handle_data(self, data):
        if self.inside:
            self.content += data

    def handle_endtag(self, tag):
        self.inside = False


def test_inline_data_stays_text_and_all_control_names_are_resolved():
    malicious = {
        "equations": ["</script><img src=x onerror=alert(1)>", "ž₂", "<!--APP-->"]
    }
    text = report.render(malicious)
    reader = _Inspect()
    reader.feed(text)
    assert json.loads(reader.content) == malicious
    assert len(set(reader.ids)) == len(reader.ids)
    assert all(
        value.startswith("#") and (value == "#" or value[1:] in reader.ids)
        for value in reader.links
    )
    app = (report.HERE / "report.js").read_text()
    controls = set(re.findall(r'(?:\$|write|row|chart)\("([a-z-]+)"', app))
    assert len(controls) > 24
    assert controls.issubset(reader.ids)
    assert "innerHTML" not in app


def test_report_is_replayable_and_declines_unrelated_contents(tmp_path):
    report.publish(tmp_path, {"readme": "example"}, False)
    report.publish(tmp_path, {"readme": "example"}, True)
    with pytest.raises(ValueError, match="Changed"):
        report.publish(tmp_path, {"readme": "new"}, False)
    assert (tmp_path / "readme").read_text() == "example"
    link = tmp_path / "linked"
    link.symlink_to(tmp_path / "readme")
    with pytest.raises(ValueError, match="link"):
        report.publish(tmp_path, {"linked": "no"}, False)
    assert len(report.release()) == 10


def test_chart_preserves_event_times_and_checks_whole_grid(monkeypatch):
    x = np.arange(15, dtype=float)
    traces = {"proposed": x, "proxy": x**2}
    monkeypatch.setattr(report.archive, "assessment_data", lambda *args: (None, traces))
    z = x * 2 + 3
    audits = {"item": {"observations": {"w": z.tolist()}}}
    ix = [*range(10, 15), *range(5, 10)]
    record = {
        "events": ["seed", "later", "earlier"],
        "lengths": [5] * 3,
        "sampling": {
            "pilot": [0, 1, 2],
            "complete": ix,
            "assessment": {"2": {"indices": [10, 14, 7, 8]}},
        },
    }
    proxy = report.decision.calibrate((x**2)[ix], z[ix], (x**2)[ix]).rms_pilot
    check = {
        "transfer_rms": [0],
        "nearest_rival": "proxy",
        "normalized_rms": {"proposed": 0, "proxy": proxy},
    }
    c = {"sensor": "w", "unit": 1, "panels": {"grid": {"refined": check}}}
    times = [np.linspace(0, 1, 5)] * 2
    out = report._curves(record, times, c, audits)
    assert out[0]["name"] == "earlier" and out[0]["sampled"] == [0, 4]
    assert out[1]["sensor"] == z[5:10].tolist() and out[1]["sampled"] == [2, 3]
    check["normalized_rms"]["proxy"] = proxy * 3
    with pytest.raises(ValueError, match="Chart"):
        report._curves(record, times, c, audits)


def test_no_spreadsheet_evaluation_and_missing_is_distinct_from_failure():
    out = report.table(
        {
            "cases": [
                {
                    "system": "=formula()",
                    "status": "no_link",
                    "fit": {"grade": "supported"},
                }
            ]
        }
    )
    row = next(csv.DictReader(out.splitlines()))
    assert row["system"] == "'=formula()"
    assert row["panel_status"] == row["retrospective_min_repeats"] == ""
    assert row["causal_role"] == "not_assessed"
