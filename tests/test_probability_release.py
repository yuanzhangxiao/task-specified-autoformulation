"""Small independent fixtures exercise each commitment without opening a challenge."""

import pytest

from scripts.probabilistic_assessment import study
from scripts.probability_challenge import release, systems


def tiny():
    yield from systems.block(171, "rotation", "pulse")


def test_design_before_outcomes_before_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(systems, "draws", tiny)
    fold, root = tmp_path / "sealed", tmp_path / "analysis"
    info = release.run("design", fold)
    assert info["n"] == 3 and not (fold / "b.json").exists()
    assert info == release.run("design", fold)
    protocol = info["protocol"]
    with pytest.raises(ValueError):
        release.run("label", fold, root, protocol, "bad")
    ref = study.run("issue", fold, root, info["manifest"])["bank"]
    with pytest.raises(ValueError, match="bank"):
        release.run("measure", fold, root, protocol, "bad")
    assert not (fold / "b.json").exists()
    released = release.run("measure", fold, root, protocol, ref)
    assert not (fold / "labels.json").exists()
    result = study.run(
        "assess", fold, root, info["manifest"], bank=ref, outcomes=released["outcomes"]
    )
    with pytest.raises(ValueError):
        release.run("label", fold, root, protocol, ref, "bad")
    labels = release.run("label", fold, root, protocol, ref, result["results"])
    assert labels == release.run("label", fold, root, protocol, ref, result["results"])
    assert labels["labels"] == study.ids.sha(fold / "labels.json")
