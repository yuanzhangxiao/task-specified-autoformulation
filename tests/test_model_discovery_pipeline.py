"""The same rule can repair, retain or request evidence on one public task."""

from __future__ import annotations

import json
import sys
from copy import deepcopy

import pytest

from scripts import run_experiment
from scripts.model_discovery import construct, fit, pipeline
from tests.test_flow_verifier_engine import reading
from tests.test_model_discovery_inputs import fresh


def one(monkeypatch):
    """Limit the test's initial pool to a single feedback graph with a bypass."""
    propose = construct.nominate_all

    def reduced(q):
        option = propose(q)["slots"]["r20"]
        return {"slots": {"single": option}}

    monkeypatch.setattr(construct, "nominate_all", reduced)


def test_repair_and_replay(tmp_path, monkeypatch):
    one(monkeypatch)
    p, s, d = fresh(tmp_path)
    obj = json.loads(s.read_text())
    s.write_text(json.dumps(obj | {"reading": reading("route_via")}))
    u = pipeline.run(p, s, d, controls=True)
    assert u["eligible"] == u["charged"] == 1
    a = u["strategies"]
    assert a["initial"]["action"] == "stop_before_revision"
    assert a["initial"]["charged"] == 0
    assert a["revision"]["action"] == "construct"
    assert a["revision"]["charged"] == a["refit"]["charged"] == 20
    assert a["revision"]["parent"] == a["refit"]["parent"] == a["initial"]["forecast"]
    assert not a["refit"]["changed"]
    assert a["revision"]["changes"]["protected"]
    assert u["physical_identity"] == "unestablished"
    monkeypatch.setattr(
        fit.solver, "evaluate", lambda *_: pytest.fail("refit on resume")
    )
    assert pipeline.run(p, s, d, controls=True, verify=True) == u
    with pytest.raises(ValueError, match="differs"):
        pipeline.run(p, s, d)


@pytest.mark.parametrize("gap", ["observation", "interpretation", "none"])
def test_cli_and_preserve_decisions(tmp_path, monkeypatch, capsys, gap):
    one(monkeypatch)
    p, s, d = fresh(tmp_path)
    obj = json.loads(s.read_text())
    if gap == "observation":
        obj["reading"] = reading("opposing_recovery")
    if gap == "interpretation":
        obj["reading"]["L2"]["remaining"] = ["Identity of the intermediate."]
    s.write_text(json.dumps(obj))
    monkeypatch.setattr(
        sys, "argv", ["run_experiment.py", "discover", "fit", *map(str, (p, s, d))]
    )
    run_experiment.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["extra_starts"] == 0
    assert summary["full_formal_support"] == (gap == "none")
    assert (
        summary["revision"]
        == {
            "none": "retain",
            "observation": "needs_more_evidence",
            "interpretation": "retain_partial_reading",
        }[gap]
    )
    assert bool(summary["open_clauses"]) == (gap == "interpretation")
    changed = deepcopy(obj)
    changed["limits"][0]["lower"] = 70
    s.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="differs"):
        pipeline.run(p, s, d, verify=True)


def test_no_candidates_are_never_a_claim_of_support(tmp_path, monkeypatch):
    monkeypatch.setattr(construct, "nominate_all", lambda _: {"slots": {}})
    p, s, d = fresh(tmp_path)
    u = pipeline.run(p, s, d)
    assert u["status"] == "no_eligible_fit" and u["primary"] is None
    assert u["strategies"] == {}
    assert pipeline.summary(u)["eligible"] == 0
    with pytest.raises(ValueError, match="order"):
        pipeline.run(p, s, d, order="refit")
