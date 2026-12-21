"""End-to-end compact experiment with held-back simulator identifiers."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.interaction_evidence import (
    challenge,
    compact,
    compact_eval,
    compact_exchange,
    supplement,
    symmetry,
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
    picked = supplement.train_choices(root)
    assert not (root / "assess").exists()
    b = compact_eval.assess(folder, panel)
    assert b == compact_eval.assess(folder, panel)
    assert b["calls"]["guided"]["valid_slots"] == 4
    v = b["cases"]["case-00"]
    assert v["arms"]["fixed_combined"]["exhaustive"]["fresh"] >= 0
    result = supplement.read(tmp_path, panel, {})
    _, evaluated = supplement.chosen_report(picked, result)
    assert len(evaluated) == 2
    picked["case-00"]["method"] = "other"
    with pytest.raises(ValueError, match="Selection changed"):
        supplement.chosen_report(picked, result)
    records = list(supplement.observations({panel: result}, {}))
    assert len(records) == 2
    assert "Fixed projection" in supplement.panel(records, "Report")
    assert "Prompt with clues" in supplement.draw_notes(tmp_path, panel, records)
    args = tuple(compact.examples(panel).training(0)["slots"])
    assert "All sign tests" in supplement.reflection_report(
        symmetry.evaluate(result["cases"], args)
    )
    monkeypatch.setattr(compact_exchange, "ProcessPoolExecutor", ThreadPoolExecutor)
    reassigned = compact_exchange.run(folder, panel, 1)
    assert compact_exchange.run(folder, panel, 1) == reassigned
    # Each synthetic reply in the test is exactly the same within each arm.
    assert reassigned["rows"]["guided"]["delta"] == pytest.approx(0)
    assert reassigned == supplement.reassignment(tmp_path, panel, result)
    assert "Own minus other" in supplement.swap_report(reassigned, result)
    with pytest.raises(ValueError, match="Unmatched compact exchange"):
        supplement.reassignment(tmp_path, panel, {"artifact_sha256": "another-fit"})
    with pytest.raises(ValueError, match="not reproduced"):
        compact_exchange.compare(
            [dict.fromkeys(compact_exchange.ARMS, (1.0, 1.0))] * 2, b["cases"]
        )
    if panel == "crossed":
        assert v["matches"]["guided"]["match"]
        assert v["arms"]["guided_combined"]["exhaustive"]["fresh"] < 1e-12
    p = root / "fit" / "case-00" / "fitted.json"
    data = json.loads(p.read_text())
    data["value"]["scale"] += 0.25
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compact_eval.assess(folder, panel)


def test_choice_uses_only_comparable_training_losses():
    assert supplement.choose({"guided": 1.0, "fixed": 0.9}) == "fixed"
    assert supplement.choose({"guided": 1.0, "fixed": 1.0 - 1e-12}) == "guided"
    with pytest.raises(ValueError):
        supplement.choose({"guided": float("nan"), "fixed": 1})
    with pytest.raises(ValueError):
        supplement.choose({"guided": 1.0, "fixed": 0.1, "fresh": 0.01})
