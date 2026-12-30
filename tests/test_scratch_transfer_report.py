"""Standalone evidence presentation must be inert, complete and immutable."""

import csv
import io
from pathlib import Path

import pytest

from scripts.scratch_transfer import registry, report


def test_plain_math_never_becomes_html(tmp_path):
    raw = "</script><script>alert(0)</script>"
    template = Path(report.__file__).with_name("review.html").read_text()
    html = report.page(template, {"text": raw, "nested": [raw]})
    assert raw.encode() not in html and html.count(b"</script>") == 2
    assert b"{{CONTENT}}" not in html and b"http:" not in html
    dest = tmp_path / "report.html"
    assert report._put(dest, html) == report._put(dest, html)
    with pytest.raises(ValueError, match="prior copy"):
        report._put(dest, b"changed")
    with pytest.raises(ValueError, match="one data block"):
        report.page("", {})
    text = report._csv([{"id": "=fake", "number": -3.0}]).decode()
    records = list(csv.DictReader(io.StringIO(text)))
    assert records == [{"id": "'=fake", "number": "-3.0"}]


def test_summary_counts_every_repetition_instead_of_selecting_a_seed():
    assert set(report._policy_order()) == set(registry.ARMS)
    assert len(report._policy_order()) == 11
    scores = {"cases": {"a": {}}, "families": {"a": "g"}}
    training = {"cases": {"a": {}}}
    for label in registry.ARMS:
        loss = 3 if label == "successor.s2" else 0
        scores["cases"]["a"][label] = {
            "nmse": loss,
            "effects": {"A": {"nmse": 2}, "B": {"nmse": 4}},
        }
        training["cases"]["a"][label] = {
            "formal": True,
            "initial_starts": 1,
            "revision_starts": 0,
            "extra_starts": 0,
            "initial_calls": 4,
            "revision_calls": 0,
            "extra_calls": 0,
            "invitation": bool(loss),
            "source": "proposal" if loss else "original",
        }
    (item,) = report._flatten(scores, training)
    assert item["successor"] == 1 and item["successor_supported"] == 3
    assert item["proposal_selected"] == 1 and item["algorithm_supported"] == 1
