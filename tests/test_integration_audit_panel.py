"""Training-only recount tests. All inputs are synthetic and local."""

from dataclasses import replace

import pytest

from scripts.discovery_llm import protocol as p
from scripts.integration_audit import effort, panel, training
from tests.test_protected_functions_routes import matched_problem


def test_reconstruct_structural_but_not_inactive_evidence():
    problem, offer, incumbent = matched_problem()
    check = training.Histories(problem.data)
    audit = check.measure(incumbent)
    training.agree(audit, offer.details["bound"])
    assert audit["material"] and audit["floor"] > 0
    model = incumbent["model"]
    direct = {"effects": ["+y1"], "factors": ["u2"]}
    expanded = model | {"flows": [*model["flows"], direct]}
    result = check.measure(incumbent | {"model": expanded})
    assert result["floor"] == 0 and not result["material"] and result["inactive_only"]
    with pytest.raises(ValueError, match="Projection"):
        training.agree(result, offer.details["bound"])
    with pytest.raises(ValueError, match="changed structural"):
        check.measure(
            incumbent | {"addition": {"target": "y1", "axes": [{"name": "u2"}]}}
        )
    with pytest.raises(ValueError, match="clean"):
        training.Histories(replace(problem.data, noisy=True))
    with pytest.raises(ValueError, match="below"):
        check.measure(incumbent | {"result": incumbent["result"] | {"loss": 0}})


def test_access_includes_feedback_but_ignores_disconnected_cycle():
    edges = {
        ("external", "a"),
        ("a", "b"),
        ("b", "other"),
        ("other", "a"),
        ("x", "y"),
        ("y", "x"),
    }
    assert training.cone(edges, "other") == {"external", "a", "b", "other"}


def record(first, failed=False, loss=0.5):
    return {
        "option": {"model": {"hidden": []}, "start": int(not first)},
        "diagnostic": {
            "budget": 8,
            "calls": 8,
            "work": {"whole": {"termination": "trf_0", "calls": 8, "unstable": 0}},
            "trials": [{"issues": ["mesh discrepancy"]}, {"issues": []}],
        },
        "result": {
            "issues": ["domain"] if failed else [],
            "theta": [float(first)],
            "loss": loss,
            "landmark": 0,
        },
    }


def test_two_start_qualification_is_not_loss_agreement():
    r = record(True)
    selected = training.realized(r["option"] | {"result": r["result"]})
    a = effort.tally([r, record(False, loss=0.9)], selected=selected)
    assert a["wide_pair"] == a["selected_wide"] == a["selected_only_capped"] == 1
    assert a["qualified_on_second"] == a["capped_qualified"] == a["mesh_failure"] == 2
    assert effort.tally([r, record(False, True)])["one_qualified"] == 1
    assert effort.tally([record(True, True), record(False, True)])["neither"] == 1
    with pytest.raises(ValueError, match="ledger"):
        effort.tally([r | {"diagnostic": r["diagnostic"] | {"calls": 9}}])


def test_duplicates_require_same_starts_and_disclose_different_results():
    a = {"slot": "one", "calls": 12, "numerics": "x", "start": "a"}
    b = a | {"slot": "two", "numerics": "y"}
    assert panel.duplicates([a], [b | {"start": "b"}]) == []
    assert panel.duplicates([a], [b]) == [
        {"first": "one", "second": "two", "calls": 12, "identical": False}
    ]


def test_panel_cannot_write_into_training(tmp_path):
    with pytest.raises(ValueError, match="own output"):
        panel.run(tmp_path, tmp_path, tmp_path, tmp_path, "a" * 64, tmp_path / "write")
    with pytest.raises(ValueError, match="training lock"):
        panel.run(*(tmp_path / "src" for _ in range(4)), "", tmp_path / "other")


def test_attempt_uses_committed_vector_and_mesh_failure(tmp_path):
    seed = {"model": {}, "theta": [0.0], "link": None}
    stamp = p.digest(seed)
    raw = {
        "plan": stamp,
        "work": {"calls": 3, "termination": "trf_0"},
        "progress": {},
        "audits": [{"issues": ["mesh discrepancy"]}],
    }
    path = tmp_path / "fits" / (stamp + ".json")
    slot = {
        "seed": seed,
        "model": {},
        "stamp": stamp,
        "receipt": p.save(path, raw),
        "slot": "one",
        "work": raw["work"],
        "progress": {},
        "result": None,
        "reasons": ["unqualified_fit"],
        "admissible": False,
        "addition": None,
        "review": None,
    }
    result = panel._attempt(tmp_path, slot)
    assert not result["qualified"] and result["checks"][0]["issues"] == [
        "mesh discrepancy"
    ]
    with pytest.raises(ValueError, match="checkpoint"):
        panel._attempt(tmp_path, slot | {"result": {"loss": 0.0}})
    with pytest.raises(ValueError, match="digest"):
        panel._attempt(tmp_path, slot | {"receipt": "a" * 64})
