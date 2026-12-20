from __future__ import annotations

import json
import re

import pytest

from scripts.graph_report import dataset
from scripts.graph_report.__main__ import render, write


def test_starts_and_scale():
    assert dataset.independent([0.0, 1.0, 2.0], [5.0, 1.0, 4.0], 2.0) == 0.5
    for output in ([1.0, 2.0], [float("inf"), 2.0, 4.0]):
        with pytest.raises(ValueError):
            dataset.independent([0.0, 1.0, 2.0], output, 2.0)
    with pytest.raises(ValueError):
        dataset.independent([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        dataset.same(1.0, 1.01)


def test_unsafe_label_and_sources(tmp_path):
    attack = {"packet": "</script><script>throw new Error()</script>"}
    report = render(attack)
    assert attack["packet"] not in report
    assert (
        json.loads(re.search(r'id="study">(.*?)</script>', report).group(1)) == attack
    )
    with pytest.raises(ValueError, match="independent"):
        write(tmp_path, tmp_path, tmp_path, [], tmp_path, tmp_path)


def test_no_omitted_bad_scores():
    methods = dict.fromkeys(dataset.ARMS, "model")
    forecast = {"status": "forecast", "predicted": {"y": [1.0, 2.0]}}
    issued = {"methods": methods, "attempts": {"model": forecast}}
    scores = {
        a: {"nmse": 1.0, "per_target": {"y": 1.0}, "warnings": []} for a in dataset.ARMS
    }
    spec = {
        "scores": scores,
        "methods": methods,
        "fold": "subset",
        "unsupported_changes": [],
    }
    row = {"targets": {"y": [1.0, 0.0]}}
    result = dataset._view(row, {"y": 2.0}, spec, issued)
    assert result["error"]["selected"] == 1.0
    scores["selected"]["nmse"] = 0.0
    with pytest.raises(ValueError, match="disagrees"):
        dataset._view(row, {"y": 2.0}, spec, issued)
    forecast["status"] = "failed"
    with pytest.raises(ValueError, match="Unissued"):
        dataset._view(row, {"y": 2.0}, spec, issued)


def test_frozen_output_is_unchanged_on_failed_resume(tmp_path):
    from scripts.graph_report.__main__ import publish

    example = {"a.csv": "one", "b.html": "first"}
    saved = publish(tmp_path, "source", example)
    assert publish(tmp_path, "source", example) == saved
    with pytest.raises(ValueError, match="changed"):
        publish(tmp_path, "source", {"c.csv": "not written", "b.html": "changed"})
    assert not (tmp_path / "c.csv").exists()
    assert (tmp_path / "b.html").read_text() == "first"
