"""The second set of schedules stays closed until all sources have committed."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.equal_expansion import breadth, breadth_check, panel, report
from tests.test_equal_expansion_breadth import configure


def test_further_events_and_budget_audit(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    monkeypatch.setattr(breadth_check, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(breadth_check, "EVENTS", 3)
    monkeypatch.setattr(breadth_check, "NEW", 3621)
    with monkeypatch.context() as ctx:
        ctx.setattr(
            panel, "simulate", lambda *_: pytest.fail("opened new schedules early")
        )
        with pytest.raises(FileNotFoundError):
            breadth_check.evaluate(tmp_path)
    breadth.train(tmp_path)
    with monkeypatch.context() as ctx:
        ctx.setattr(breadth_check, "NEW", panel.FRESH)
        with pytest.raises(ValueError, match="Repeated schedule"):
            breadth_check.evaluate(tmp_path)
    saved = breadth_check.evaluate(tmp_path)
    assert saved == breadth_check.evaluate(tmp_path)
    index, rows = breadth_check.load(tmp_path)
    assert index == saved
    summary = breadth_check.summarize(rows)
    tables = report._broad_tables(rows)
    assert len(tables["broader-draws.csv"].splitlines()) == 16
    assert summary["draws"] == 3 and summary["max_nmse_change"] < 1e-7
    assert (
        summary["methods"]["priced"]["subsets"]
        > summary["methods"]["reserve"]["subsets"]
    )
    for draw in rows["case-000"]["draws"].values():
        draw["scores"]["20b"]["subsets"] += 1
    with pytest.raises(ValueError, match="Mismatched expansion"):
        breadth_check.summarize(rows)
