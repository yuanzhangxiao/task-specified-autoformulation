"""Matched prompt replay keeps the solver and training criteria fixed."""

from scripts.curve_families import positive
from scripts.interaction_evidence import pilot


def test_no_usable_shapes_is_visible_and_replays_parent(tmp_path):
    box = positive.make("product")
    result = pilot.scalar(tmp_path, "input", box, {"catalog": {"forms": []}})
    assert set(result["arms"]) == {"catalog_proposed", "catalog_combined"}
    for row in result["arms"].values():
        assert row["nmse"] == result["parent"]["nmse"]
        assert row["solves"] == 0 and row["terms"] == []
        assert row["masked_replays"] == 10


def test_early_return_for_unresolved_response(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot.joint, "_test", lambda *args: {"status": "unresolved"})
    result = pilot.protected_edit(tmp_path, "input", None, None, [], {}, {}, ("X",))
    assert result == {"status": "unresolved"}


def test_shared_three_slot_budget_and_separate_initialization(tmp_path):
    box = positive.make("product")
    original = ["sin(X+Y)", "X*Y", "tanh(X)"]
    ideas = {"surface": {"forms": original}}
    result = pilot.scalar(tmp_path, "fit", box, ideas)
    assert result == pilot.scalar(tmp_path, "fit", box, ideas)
    for item in result["arms"].values():
        assert item["solves"] <= 6
        assert item["nmse"] < 1e-8
        assert item["novelty"]["counts"]["distinct"] > 0
