"""Exercise the one-candidate training rehearsal with the actual paired solver."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import rehearsal_fit as study
from tests.test_candidate_fitting import _case


def test_bounded_recovery_from_fresh_ordinary_start():
    args = _case()
    before = deepcopy(args)
    result = study.fit(*args, calls_per_start=20)
    assert args == before
    assert result["ordinary"]["decision"]["action"] == "continue_fit"
    assert result["recovery"]["decision"]["action"] == result["status"] == "retain"
    assert result["metrics"]["nmse"] < 1e-15
    assert result["metrics"]["numerical_agreement"]
    assert result["metrics"]["effective_sources"] == result["fit"]["effective_sources"]
    assert result["fit"]["parameters"]["b"] == pytest.approx(2.0)
    assert result["audit"]["input_use"]["u"]["sensitivity"]["passed"]
    assert not result["audit"]["reasons"]
    assert result["curves"] == result["recovery"]["curves"]
    budget = result["budget"]
    assert budget["ordinary_calls"] <= budget["ordinary_limit"] == 40
    assert 0 < budget["recovery_calls"] <= budget["recovery_limit"]
    assert budget["search_calls"] == sum(
        record["search_calls"] for record in (result["ordinary"], result["recovery"])
    )
    assert budget["sensitivity_calls"] > 0
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert study.fit(*args, calls_per_start=20) == result


def test_skip_when_settled_or_switched_off(monkeypatch):
    def forbidden(*_, **__):
        pytest.fail("Unexpected continuation")

    monkeypatch.setattr(study.recovery, "run", forbidden)
    settled = study.fit(*_case(), calls_per_start=90)
    assert settled["status"] == "retain" and settled["recovery"] is None
    limited = study.fit(*_case(), calls_per_start=20, recover=False)
    assert limited["status"] == "continue_fit" and limited["fit"]
    assert limited["budget"]["recovery_limit"] == 0


def test_preserve_unsettled_checkpoint_and_reject_broken_intake(monkeypatch):
    c, s, t = _case()

    def failed(*_, **__):
        raise ValueError("No admissible start on independent backoff path")

    monkeypatch.setattr(study.recovery, "run", failed)
    result = study.fit(c, s, t, calls_per_start=20)
    assert result["fit"] == result["ordinary"]["fit"]
    assert result["status"] == "continue_fit" and result["recovery"]["failure"]
    result["ordinary"]["input_sha256"] = "stale"
    with pytest.raises(ValueError, match="Changed candidate"):
        study._continue(c, s, t, result["ordinary"], {})
    result["ordinary"]["fit"]["effective_sources"]["y"] = []
    with pytest.raises(ValueError, match="fitted graph"):
        study._audit(c, s, t, result["ordinary"])


def test_wrong_split_or_missing_obligation_never_reaches_recovery(monkeypatch):
    c, s, t = _case()

    def forbidden(*_, **__):
        pytest.fail("Unexpected solver")

    monkeypatch.setattr(study.ordinary, "_Engine", forbidden)
    s["graph"]["sources"]["y"].remove("u")
    s["formula"]["equations"]["y"] = "a*d+c*v"
    del s["formula"]["parameters"]["b"]
    result = study.fit(c, s, t)
    assert result["status"] == "repair_path" and not result["audit"]
    assert result["budget"]["search_calls"] == 0
    with pytest.raises(ValueError, match="boolean"):
        study.fit(c, s, t, recover=1)
    t[-1]["trajectory_id"] = "test_0"
    with pytest.raises(ValueError, match="train"):
        study.fit(c, s, t)
