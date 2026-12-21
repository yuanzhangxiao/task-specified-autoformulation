"""Exercise a small blind block from cached mock replies to separate schedules."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.interaction_evidence import (
    audit,
    forecast,
    selection,
    specificity,
    transfer,
)
from tests.test_prompt_20b_transport import reply, run


def test_no_scoring_before_complete_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "N", 2)
    monkeypatch.setattr(transfer, "SHIFTS", (0,))
    monkeypatch.setattr(transfer, "FRESH", 7000)
    monkeypatch.setattr(transfer, "identity", lambda: {"prompt": 1})
    monkeypatch.setattr(selection, "identity", lambda: {"fit": 1})
    monkeypatch.setattr(selection, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(specificity, "ProcessPoolExecutor", ThreadPoolExecutor)
    transfer.freeze(tmp_path)
    with pytest.raises(ValueError, match="Incomplete"):
        selection.select(tmp_path)

    def mock(_url, body):
        evidence = json.loads(body["messages"][-1]["content"])
        sign = "+" if "local_rate_evidence" in evidence else "-"
        content = {"first": f"sin(X{sign}Y)", "second": "X**7", "third": "complex(X)"}
        return reply(body, json.dumps(content))

    run(tmp_path / "round-0" / "20b", mock)
    a = selection.select(tmp_path, 1)
    assert selection.select(tmp_path, 1) == a
    assert len(a["cases"]) == 2
    b = forecast.assess(tmp_path)
    assert b == forecast.assess(tmp_path)
    assert b["cases"][0]["rows"][0]["ideas"]["surface"]["match"]["match"]
    assert b["cases"][1]["rows"][0]["ideas"]["catalog"]["match"]["match"]
    assert (
        b["cases"][0]["rows"][0]["arms"]["surface_combined"]["exhaustive"]["fresh"]
        < 1e-12
    )
    result = audit.transfer_results(tmp_path)
    assert result["calls"]["surface"]["usable"] == 2
    specificity.fit_all(tmp_path, 1)
    exchange = specificity.collect(tmp_path)
    assert exchange == specificity.collect(tmp_path)
    assert abs(exchange["rows"]["difference_combined"]["delta"]) < 1e-12
    rec = tmp_path / "selection" / "r0-00" / "result.json"
    data = json.loads(rec.read_text())
    data["value"]["scale"] = 1
    rec.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        forecast.assess(tmp_path)
