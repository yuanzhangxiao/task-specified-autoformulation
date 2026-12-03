"""Report only matched sealed results, including explicitly failed forecasts."""

from html.parser import HTMLParser
from urllib.parse import unquote

import pytest

from scripts import run_bounded_rehearsal as run
from scripts.report_bounded_rehearsal import render
from tests.test_run_bounded_rehearsal import TinyTask


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"src", "href"} and value and not value.startswith("#"):
                self.urls.append(value)


def test_report_requires_sealed_scores_and_shows_failures(tmp_path):
    tasks = {"a": TinyTask(tmp_path), "b": TinyTask(tmp_path, fail=True)}
    plan = run.prepare(tmp_path, tasks, {})
    run.freeze(tmp_path, tasks, plan)
    run.forecast_all(tmp_path, tasks, plan)
    with pytest.raises(FileNotFoundError):
        render(tmp_path)
    run.assess(tmp_path, tasks, plan)
    doc = render(tmp_path).read_text()
    assert "forecast failed (Divergence)" in doc and "linear response" in doc
    assert "x&#x27; = 2u" in doc and "0/1" in doc
    parsed = Links()
    parsed.feed(doc)
    assert len(list((tmp_path / "figures").glob("*.png"))) == 2
    assert all((tmp_path / unquote(url)).is_file() for url in parsed.urls)
    (tmp_path / "b/forecasts/val_1/linear.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        render(tmp_path)
