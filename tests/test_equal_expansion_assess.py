"""End-to-end forecast test on an old control with stubbed responses."""

from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import pytest

from scripts.equal_expansion import (
    analysis,
    assess,
    panel,
    report,
    select,
    timing,
    verify,
)
from tests.test_equal_expansion_selection import prepared


def control(root, monkeypatch):
    # Keep the real evaluation schedules closed for the prospective experiment.
    monkeypatch.setattr(panel, "TRAIN", 107)
    monkeypatch.setattr(panel, "FRESH", 418)
    monkeypatch.setattr(panel, "draw", lambda: (panel.Law("direction", 3, "sin"),))
    monkeypatch.setattr(assess, "EVENTS", 3)
    monkeypatch.setattr(assess, "ProcessPoolExecutor", ThreadPoolExecutor)
    prepared(root, monkeypatch)


def test_only_join_after_all_training_is_sealed(tmp_path, monkeypatch):
    control(tmp_path, monkeypatch)
    select.select(tmp_path, False, 4)
    with monkeypatch.context() as ctx:
        ctx.setattr(panel, "simulate", lambda *_: pytest.fail("opened forecast"))
        with pytest.raises(FileNotFoundError):
            assess.assess(tmp_path, blocks=4)
    select.select(tmp_path, True, 4)
    summary = assess.assess(tmp_path, blocks=4)
    assert summary == assess.assess(tmp_path, blocks=4)
    saved, results = assess.load(tmp_path, blocks=4)
    assert saved == summary
    assert saved["calls"]["usable"] == 3
    row = results["case-000"]
    assert row["shape"] == "sin(X+Y)"
    stats = analysis.analyze(results, saved["calls"])
    assert stats["coverage"]["20b"]["offered_match"] == 3
    assert stats["results"]["all"]["methods"]["combined"]["mean"] < 1e-11
    for response in row["draws"].values():
        assert response["20b_proposed_match"]
        score = response["scores"]["20b"]
        assert score["selected_match"]
        assert score["fresh"] < 1e-11
        assert score["effect_relative_error"] < 1e-5
        assert len(row["series"]["curves"][score["curve"]]) == 3
    saved_score = tmp_path / "assess/case-000/score.json"
    saved_score.write_text(saved_score.read_text().replace("sin(X+Y)", "X-Y"))
    with pytest.raises(ValueError, match="digest"):
        assess.load(tmp_path, blocks=4)


def test_timed_comparison_requires_complete_ledger(tmp_path, monkeypatch):
    control(tmp_path, monkeypatch)
    monkeypatch.setattr(timing, "COUNT", 4)
    monkeypatch.setattr(timing, "ProcessPoolExecutor", ThreadPoolExecutor)
    select.select(tmp_path, False)
    select.select(tmp_path, True)
    ledger = timing.profile(tmp_path)
    assert ledger == timing.profile(tmp_path)
    with pytest.raises(FileNotFoundError):
        assess.assess(tmp_path)
    timing.allocate(tmp_path, freeze=True)
    assess.assess(tmp_path)
    saved, data = assess.load(tmp_path)
    s = analysis.analyze(data, saved["calls"])
    assert s["timing"]["mean_blocks"] == 2
    assert "deterministic_time vs combined" in s["results"]["all"]["comparisons"]
    verified = verify.check(tmp_path)
    assert verified["results"]["comparisons"] == 15
    assert verified["results"]["max_nmse_change"] < 1e-7
    assert verified == verify.check(tmp_path)
    exported = report.export(tmp_path)
    assert exported["results"] == s["results"]
    assert exported["novel_inputs"]["common_after_start"] == {"8": 3}
    with ZipFile(tmp_path / "equal-expansion.zip") as bundle:
        assert bundle.testzip() is None
        assert len(bundle.read("compute.csv").splitlines()) == 4
        assert len(bundle.read("schedules.csv").splitlines()) == 10
        assert b"<!--STUDY-->" not in bundle.read("REPORT.html")
    data["case-000"]["shape"] = "</script><b>probe</b>"
    assert data["case-000"]["shape"] not in report.html(exported, data)
