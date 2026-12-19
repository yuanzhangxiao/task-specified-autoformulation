"""A public problem should be reproducible with only documented commands."""

import json

import pytest

from scripts.graph_release import example, research


def test_example_and_opposite_claim(tmp_path):
    info = example.make(tmp_path)
    assert example.make(tmp_path) == info
    probe = json.loads((tmp_path / "events.json").read_text())
    good = research.fit(tmp_path / "one", tmp_path / "public")
    bad = research.fit(tmp_path / "two", tmp_path / "forbidden")
    assert good["route"] != "abstain" and good["models"]
    assert bad["route"] == "abstain" and not bad["models"]
    assert bad["scientific_review"]["bounded_evidence"]["proofs"]
    f = research.predict(tmp_path / "one", probe)
    y = f["predictions"][0]["level"]
    assert y[0] == 2 and y[-1] == pytest.approx(2.21875)
    (tmp_path / "events.json").write_text("[]")
    with pytest.raises(ValueError, match="differs"):
        example.make(tmp_path)
