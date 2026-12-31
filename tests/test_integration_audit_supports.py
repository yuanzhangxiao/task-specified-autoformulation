"""Independent legacy adapter checks using invented clean schedules only."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.integration_audit import menus, supports, training
from scripts.model_discovery import construct
from tests.test_protected_functions_routes import matched_problem


def test_blind_legacy_replay_and_menu_identity():
    problem, _, _ = matched_problem()
    history = training.Histories(problem.data)
    graph = construct.nominate_all(problem)
    table = history.catalogue.report()["y1"]
    assert table["minimal"] == [["history:u1", "history:u2"]]
    assert history.support("y1", {"u1"})["status"] == "contradicted"
    assert history.support("y1", {"u1", "u2"})["status"] == "screened"
    result = menus.examine(history, graph)
    assert result["status"] == "checked" and result["counts"]["pool"] > 0
    with pytest.raises(ValueError, match="Different enumeration"):
        changed = deepcopy(graph)
        changed["joint"]["counts"]["emitted"] += 1
        menus.examine(history, changed)
    with pytest.raises(ValueError, match="Priority"):
        changed = deepcopy(graph)
        changed["slots"]["j00"]["start"] = 1
        menus.examine(history, changed)
    with pytest.raises(ValueError, match="screening"):
        changed = deepcopy(graph)
        changed["joint"]["priority"].pop()
        menus.examine(history, changed)


def test_jointly_excited_drivers_are_choices_not_two_individual_diagnoses():
    t = matched_problem()[0].data
    rows = deepcopy(t.rows)
    for row in rows:
        # Aliased public signals, varying from one schedule to the next.
        row["inputs"]["drive"] = list(row["auxiliaries"]["load"])
        row["targets"]["position"] = [0.0, *row["inputs"]["drive"][1:]]
    controls = supports.Catalogue.from_training(replace(t, rows=rows))
    table = controls.report()["y1"]
    assert sorted(table["minimal"]) == [["history:u1"], ["history:u2"]]
    assert len(table["constraints"]) == 1
    assert len(table["constraints"][0]["at_least_one_of"]) == 2
    assert controls.check("y1", frozenset())["status"] == "contradicted"
    for signal in ("u1", "u2"):
        assert controls.check("y1", frozenset([signal]))["status"] == "screened"


def test_disagreeing_replicas_cannot_be_resolved_by_adding_a_driver():
    t = matched_problem()[0].data
    rows = deepcopy(t.rows)
    rows[1]["inputs"] = rows[0]["inputs"]
    rows[1]["auxiliaries"] = rows[0]["auxiliaries"]
    table = supports.Catalogue.from_training(replace(t, rows=rows)).report()["y1"]
    assert table["status"] == "contradicted" and not table["minimal"]
    with pytest.raises(ValueError, match="Unsupported assumption"):
        supports.Catalogue.from_training(replace(t, noisy=True))
    with pytest.raises(ValueError, match="gap"):
        supports.Catalogue.from_training(t, half_gap_sd=-0.01)
