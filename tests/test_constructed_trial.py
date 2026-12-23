"""End-to-end synthetic assessment with no access to a generating family."""

import numpy as np
import pytest

from scripts.constructed_assessment import construction, task, trial
from tests.test_constructed_task import packet


def test_multiple_restrictions_from_one_decision_and_lock():
    cfg = task.settings()
    t = task.prepare(packet(query=2, memory=True), cfg)
    law = trial.issue(t, cfg)
    b = max(law.menus["graph"], key=lambda m: m.logweight).law.mu
    r = trial.evaluate(t, law, b, cfg)
    assert set(r["submission"]) == set(cfg["methods"])
    assert r["submission"]["graph"]["keep"] == ["H"]
    assert r["specification"]["questions"]["current_only"]["proposal"] == [["H"]]
    assert r == trial.evaluate(t, law, b, cfg)
    assert trial.evaluate(t, law, np.zeros_like(b), cfg)["submission"]["graph"][
        "keep"
    ] == list("NCH")
    with pytest.raises(ValueError, match="mismatch"):
        trial.evaluate(task.prepare(packet(), cfg), law, b, cfg)
    assert trial.issue(t, cfg).record == law.record


def test_failed_fit_does_not_become_evidence_or_erase_other_arms(monkeypatch):
    cfg = task.settings() | {"size": 40}

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError

    monkeypatch.setattr(construction, "search_bank", fail)
    t = task.prepare(packet(query=0), cfg)
    law = trial.issue(t, cfg)
    assert law.record["work"]["graph"]["failure"] == "LinAlgError"
    b = t.d.b[:, 0, 1:].ravel() * 20
    out = trial.evaluate(t, law, b, cfg)
    for method in ("graph", "single", "graph_posterior", "graph_exchange", "hybrid"):
        assert out["submission"][method]["keep"] == list("NCH")
        assert out["submission"][method]["prob"] is None
    assert out["submission"]["energy"]["keep"] == list("CH")
    assert out["probabilities"]["broad"]["raw"]


def test_uninformative_schedule_never_rejects_using_search_alone():
    cfg = task.settings() | {"size": 40}
    raw = packet()
    x = np.asarray(raw["b"]["x"])
    x[:, raw["query"]] = 0.0
    raw["b"]["x"] = x.tolist()
    t = task.prepare(raw, cfg)
    law = trial.issue(t, cfg)
    assert law.geometry.dimensions == (0, 0)
    out = trial.evaluate(t, law, t.a, cfg)
    for method, value in out["submission"].items():
        if not method.endswith("_posterior"):
            assert value["keep"] == list("NCH")
            assert value["prob"] is None
