"""End-to-end compact experiment with held-back simulator identifiers."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.interaction_evidence import (
    challenge,
    compact,
    compact_eval,
    supplement,
    transfer,
)
from tests.test_prompt_20b_transport import reply, run


@pytest.mark.parametrize("panel", ["crossed", "random"])
def test_sample_with_same_instruction_and_strict_fit_boundary(
    panel, tmp_path, monkeypatch
):
    folder = tmp_path / "compact"
    challenge.draw()
    monkeypatch.setattr(transfer, "N", 2)
    monkeypatch.setattr(compact, "identity", lambda: {"stage": 1})
    monkeypatch.setattr(compact_eval, "identity", lambda: {"review": 1})
    monkeypatch.setattr(compact_eval, "ProcessPoolExecutor", ThreadPoolExecutor)
    compact.freeze(folder, panel)

    def generated(_, body):
        guided = "dependency_clues" in json.loads(body["messages"][1]["content"])
        formulas = {
            "first": "sin(X+Y)" if guided else "tanh(X-Y)",
            "second": "X",
            "third": "X**8",
        }
        return reply(body, json.dumps(formulas))

    with pytest.raises(ValueError, match="Incomplete"):
        compact_eval.fit(folder, panel)
    root = folder / panel
    run(root / "20b", generated)
    a = compact_eval.fit(folder, panel, workers=1)
    assert compact_eval.fit(folder, panel, workers=1) == a
    b = compact_eval.assess(folder, panel)
    assert b == compact_eval.assess(folder, panel)
    assert b["calls"]["guided"]["valid_slots"] == 4
    v = b["cases"]["case-00"]
    assert v["arms"]["fixed_combined"]["exhaustive"]["fresh"] >= 0
    result = supplement.read(tmp_path, panel, {})
    records = list(supplement.observations({panel: result}, {}))
    assert len(records) == 2
    assert "Fixed projection" in supplement.panel(records, "Report")
    assert "Prompt with clues" in supplement.draw_notes(tmp_path, panel, records)
    if panel == "crossed":
        assert v["matches"]["guided"]["match"]
        assert v["arms"]["guided_combined"]["exhaustive"]["fresh"] < 1e-12
    p = root / "fit" / "case-00" / "fitted.json"
    data = json.loads(p.read_text())
    data["value"]["scale"] += 0.25
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compact_eval.assess(folder, panel)
