"""Evaluation should fail closed on broken joins and use paired experimental blocks."""

import json

import numpy as np
import pytest

from scripts.probabilistic_assessment import study
from scripts.probability_challenge import metrics, release, score, systems


def test_brier_roc_and_decisive_ties():
    assert metrics.brier([0.75, 0.25, 0], 0) == 0.125
    assert metrics.brier([1, 0, 0], 1) == 2
    assert metrics.brier([1 / 3] * 3, 2) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        metrics.brier([0.4, 0.3, 0.4], 2)
    q = metrics.binary([0.1, 0.2, 0.2, 1.0], [0, 0, 1, 1])
    assert q["auc"] == pytest.approx(3.5 / 4)
    assert q["bins"][-1]["tenth"] == 9
    assert q["high"] == 1 and q["wrong_high"] == 0
    assert metrics.binary([0, 0], [1, 1])["auc"] is None
    with pytest.raises(ValueError):
        metrics.binary([np.nan], [1])


def test_paired_resampling():
    rows = [
        {
            "family": "a",
            "regime": "b",
            "block": i,
            "class": k,
            "brier_central": 0.25,
            "brier_old": 0.5 if k != "N" else None,
        }
        for i in range(4)
        for k in "NCH"
    ]
    result = metrics.contrast(rows, "old", draws=100)
    assert result["n"] == 8 and result["interval"] == [-0.25, -0.25]
    assert result == metrics.contrast(rows[::-1], "old", draws=100)
    with pytest.raises(ValueError, match="Incomplete"):
        metrics.contrast(rows[1:], "old")
    with pytest.raises(ValueError, match="Duplicate"):
        metrics.contrast(rows + rows, "old")


def demo():
    for seed, regime in enumerate(("pulse", "step", "tied"), start=501):
        yield from systems.block(seed, "cascade", regime)


def test_score_frozen_decisions_and_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(systems, "draws", demo)
    folder, root, report = (tmp_path / v for v in ["design", "root", "report"])
    a = release.run("design", folder)
    m = a["manifest"]
    bank = study.run("issue", folder, root, m)["bank"]
    b = release.run("measure", folder, root, a["protocol"], bank)
    result = study.run("assess", folder, root, m, bank=bank, outcomes=b["outcomes"])
    receipt = release.run(
        "label", folder, root, a["protocol"], bank, result["results"]
    )["release"]
    tok = score.run(folder, root, report, receipt)
    assert tok == score.run(folder, root, report, receipt)
    data = json.loads((report / "summary.json").read_text())
    assert data["all"]["n"] == 9 and data["all"]["both"] == 3
    assert data["primary"]["spherical"]["n"] == 3
    assert data["all"]["binary"]["material"]["n"] == 6
    assert data["all"]["binary"]["material_history"]["n"] == 3
    assert data["all"]["unavailable"] == 3
    assert data["groups"]["regime"]["tied"]["binary"]["effect"] == {"n": 0}
    (report / "cases.csv").write_text("wrong")
    with pytest.raises(ValueError, match="Conflicting"):
        score.run(folder, root, report, receipt)
    (folder / "labels.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed release"):
        score.run(folder, root, report, receipt)
