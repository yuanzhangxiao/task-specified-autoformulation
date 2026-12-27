"""Replay old typed fits under new predicates without weakening numerical admission."""

from dataclasses import asdict, replace

import pytest

from scripts.effect_verifier import library
from scripts.feedback_paths import audit
from scripts.flow_verifier import corpus, replay, verify
from scripts.graph_release import locks
from scripts.independent_verifier import training
from tests.test_effect_verifier_pipeline import choice
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B


def test_json_boundary_only_changes_storage_type(tmp_path):
    rows, model = oscillator()
    t = training.Training.prepare(B, rows)
    trial = {
        "result": training.sparse_fit(t, model, 0),
        "option": {"model": asdict(model)},
    }
    r = audit.Profile.revised(B, trial)
    entry = {
        "graph": locks.plain(library.identity(r)),
        "loss": trial["result"]["loss"],
        "cases": {"effects": {"checks": [{}]}},
    }
    j = corpus.Job(
        "sample", "t", "c", {"models": {"slot": entry}}, {"slot": trial}, {}, {}, {}
    )
    m = replay.restore(j, tmp_path, t, "slot")
    assert m.r.profile.declared == r.declared
    assert isinstance(m, verify.Fit)
    with pytest.raises(ValueError, match="Missing typed"):
        replay.restore(replace(j, fits={}), tmp_path, t, "slot")
    entry["graph"]["active"] = []
    with pytest.raises(ValueError, match="topology"):
        replay.restore(j, tmp_path, t, "slot")


def test_conflict_free_priority_never_promotes_an_unknown():
    a = choice("a", 0.01, "conflict")
    b = choice("b", 0.03, "unresolved")
    c = choice("c", 0.02, "consistent")
    s = replay.arm_summary([a, b], True)["complete"]
    assert s["scientific_first"]["status"] == "provisional"
    assert s["primary"]["key"] == "a" and s["scientific"] is None
    t = replay.arm_summary([a, b, c], False)
    assert t["complete"]["scientific"] is None
    assert t["declared"]["scientific"]["key"] == "c"
    assert t["declared"]["scientific_first"]["choice"]["key"] == "c"
