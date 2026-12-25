"""Fresh systems, independent evidence and complete prospective replay."""

import json

import numpy as np
import pytest

from scripts.probability_challenge import confirm, transfer


@pytest.mark.parametrize("family", transfer.FAMILIES)
def test_different_past_at_equal_current(family):
    u = np.zeros((2, 21))
    u[1, 1:7] = 1.15
    c, h = transfer.laws(family, u, np.zeros_like(u), 0.16)
    assert np.all(c[0, 7:] == c[1, 7:]) and np.any(c[0] != c[1])
    assert np.all(h[:, 0] == 0) and np.any(h[0, 7:] != h[1, 7:])


def test_design_families_and_truth():
    draws = list(transfer.draws(712, 1))
    assert len(draws) == len(transfer.FAMILIES) * len(transfer.REGIMES) * 3
    assert len({d.identifier for d in draws}) == len(draws)
    for d in draws:
        t = d.truth
        if t["regime"] == "tied":
            assert t["x"] == t["z"] == [0, None]
        if t["regime"] == "unexcited":
            assert t["x"][1] == t["z"][1] == 0
        if t["regime"] == "weak_training":
            i = d.public["query"]
            assert np.max(np.abs(np.asarray(d.public["a"]["x"])[:, i])) < 0.08


def test_provenance_and_report(tmp_path, monkeypatch):
    generator = transfer.draws

    def tiny():
        return (
            d
            for d in generator(8531, 1)
            if d.truth["family"] == "transient"
            and d.truth["regime"] in ("small_command", "step", "tied")
        )

    monkeypatch.setattr(transfer, "draws", tiny)
    run = confirm.run
    plan = run("design", tmp_path)
    assert plan["count"] == 9 and not (tmp_path / "data").exists()
    with pytest.raises(ValueError, match="Changed release"):
        run("issue", tmp_path, "bad")
    issue = run("issue", tmp_path, plan["digest"])
    assert not (tmp_path / "data/b.json").exists()
    measured = run("assess", tmp_path, issue["digest"])
    assert not (tmp_path / "data/labels.json").exists()
    result = run("score", tmp_path, measured["digest"])
    assert result == run("score", tmp_path, measured["digest"])
    q = json.loads((tmp_path / "scores/summary.json").read_text())
    assert q["brier_difference"]["n"] == 3
    assert q["detection_difference"]["n"] == 4
    assert q["by"]["regime"]["tied"]["joint"]["N"] == {"NCH": 1}
    (tmp_path / "joint.json").write_text("{}")
    with pytest.raises(ValueError, match="Different export"):
        run("score", tmp_path, measured["digest"])
