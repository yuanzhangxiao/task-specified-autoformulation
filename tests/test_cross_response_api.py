"""An end-to-end test using the existing public example and an explicit conflict."""

import json

import pytest

from scripts.cross_response import api
from scripts.graph_release import example


def test_original_disclosures_are_retained(tmp_path):
    source = tmp_path / "toy"
    example.make(source)
    root = tmp_path / "run"
    packet = source / "public"
    first = api.fit(root, packet)
    assert first == api.fit(root, packet)
    assert first["action"] == "no_compatible_editor"
    assert first["choice"] is None
    events = json.loads((source / "events.json").read_text())
    result = api.predict(root, events)
    assert result["experimental"] is None
    assert result["registered"]["report"] == first["disclosure"]
    assert len(result["registered"]["predictions"]) == 1
    with pytest.raises(ValueError, match="input-only"):
        api.predict(root, [dict(events[0], targets={})])
    with pytest.raises(ValueError):
        api.fit(root, packet, mode="metrics")


def test_refusals_cannot_be_repaired_by_the_fitter(tmp_path):
    source = tmp_path / "toy"
    example.make(source)
    root = tmp_path / "run"
    first = api.fit(root, source / "forbidden")
    assert first["action"] == "abstained" and first["choice"] is None
    with pytest.raises(ValueError, match="eligible parent"):
        api.predict(root, [])
    with pytest.raises(ValueError, match="protection"):
        api.fit(root, source / "public", mode="unchecked")
