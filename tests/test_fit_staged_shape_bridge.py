"""A rejected equation cannot spend a fit, and interrupted work cannot spend twice."""

from copy import deepcopy

import pytest

from scripts import fit_staged_shape_bridge as bridge
from tests.test_shape_equation_nomination import setup


def test_rejected_slot_is_skipped_and_interrupted_slot_is_never_retried(
    tmp_path, monkeypatch
):
    graph, rows = setup("differential", ("u", "y"))
    formula = {
        "equations": {"y": "a * u"},
        "initializers": {},
        "parameters": {"a": 1.0},
    }
    group = {
        "panel": "graph-00",
        "bounds": [],
        "row": {
            "formulas": [
                {
                    "formula": formula,
                    "formula_id": "bad",
                    "prefit": {"status": "pointwise_conflict"},
                },
                {
                    "formula": formula,
                    "formula_id": "good",
                    "prefit": {"status": "eligible"},
                },
            ],
            "graph": graph,
            "origin": "pool",
            "structure_sha256": "id",
            "case": "toy",
            "dataset": "toy",
        },
    }
    calls = []
    actual = bridge.fitting._fit_one

    def stop(graph, formula, train, bounds, rank):
        if formula is None:
            return actual(graph, formula, train, bounds, rank)
        calls.append(rank)
        raise RuntimeError("process stopped after reservation")

    monkeypatch.setattr(bridge.fitting, "_fit_one", stop)
    args = tmp_path, group, rows, {}
    with pytest.raises(RuntimeError, match="process stopped"):
        bridge._panel(args)
    assert calls == [1]
    result = bridge._panel(args)
    assert [x["status"] for x in result] == ["excluded_before_fit", "interrupted"]
    assert result[1]["seed"] == bridge.fitting.SEEDS[1]
    assert calls == [1]
    assert bridge._panel(args) == result


def test_no_fit_plan_for_entirely_rejected_graph(tmp_path, monkeypatch):
    group = {
        "row": {
            "formulas": [],
            "case": "toy",
            "dataset": "toy",
            "origin": "repaired",
            "graph": {},
        },
        "panel": "g",
        "bounds": [],
    }
    monkeypatch.setattr(
        bridge.fitting, "fit_arm", lambda *a, **kw: pytest.fail("rejected graph")
    )
    assert bridge._panel((tmp_path, deepcopy(group), [], {})) == []


def test_basin_depth_bound_is_bound_to_its_current_public_words(tmp_path):
    from pathlib import Path

    from autoformalism.research.preproposal_cases import BASIN

    words = Path("configs/detention_prompts/coupled.md").read_text()
    packet = tmp_path / BASIN
    packet.mkdir()
    path = packet / "proposer_prompt.txt"
    path.write_text(words)
    brief = {
        "scientific_context": words,
        "public_variables": [{"name": "h_down", "data_role": "target"}],
    }
    record = bridge._bounds(brief, BASIN, tmp_path)["h_down"]
    assert record["lower"] == 0 and record["basis"] == "public_storage_and_depth"
    assert "nonnegative stored water" in record["requirement"]
    for original in ("downstream water depth", "nonnegative stored water"):
        changed = words.replace(original, "different public specification")
        path.write_text(changed)
        with pytest.raises(ValueError, match=r"binding|public prompt"):
            bridge._bounds(brief | {"scientific_context": changed}, BASIN, tmp_path)
