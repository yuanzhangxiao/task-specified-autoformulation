"""Forecast locking, fallback and changed-decision checks for grouped runs."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import compare
from scripts.graph_extrapolation import extension as ex


def selection():
    return {
        "models": {"cycle": {"gain": 1.2}, "oscillator": {"gain": 2}},
        "domains": {"b": "unrestricted"},
        "sd": {"b": 2},
        "use": "cycle",
    }


def recorded():
    return {
        "packet": "p",
        "fold": "f",
        "event": "q",
        "methods": {"selected": "prior"},
        "scores": {"selected": {"nmse": 1.0}},
    }


def request():
    return {
        "time": [0.0, 1.0],
        "initial": {"b": 3.0},
        "inputs": {"a": [1.0, 2.0]},
        "auxiliaries": {},
        "covariates": {},
    }


def test_extension_failure_and_replay(monkeypatch):
    def fake(m, r):
        assert "targets" not in r
        if m["gain"] < 2:
            raise ArithmeticError("Bad result")
        return {"b": [3.0, 4.0]}

    for fn in ex.plateau.FAMILIES.values():
        monkeypatch.setattr(fn, "predict", fake)
    d = selection()
    q = request()
    event = ex.predict(d, q)
    assert event["method"] == "oscillator"
    assert event["attempts"]["cycle"]["status"] == "failed"
    monkeypatch.setattr(ex.replay, "loop", lambda *a, **k: {"b": [3.0, 4.0]})
    assert ex.audit(d, q, event) == {"oscillator": 0}
    with pytest.raises(ValueError, match="Request differs"):
        ex.audit(d, {}, event)
    event["attempts"]["oscillator"]["predicted"]["b"][1] = 5.0
    with pytest.raises(ValueError, match="replay failed"):
        ex.audit(d, q, event)


def test_retain_and_replace_scores():
    e = recorded()
    labels = {("p", "q"): {"targets": {"b": [3.0, 6.0]}}}
    d = {"p/f": selection()}
    forecasts = {
        "p/f": {
            "q": {
                "method": "cycle",
                "attempts": {
                    "cycle": {
                        "status": "forecast",
                        "predicted": {"b": [3.0, 5.0]},
                        "warnings": [],
                    }
                },
            }
        }
    }
    records = ex.compare_all([e], labels, d, forecasts)
    check = ex.summary(records)
    assert check["after"] == 0.25 and check["better"] == 1
    assert records[0]["previous"] == "prior" and records[0]["method"] == "cycle"
    assert ex.summary(ex.compare_all([e], labels, d, {}))["changed"] == 0
    with pytest.raises(ValueError, match="Missing forecast"):
        ex.compare_all([e], labels, d, {"p/f": {}})
    with pytest.raises(ValueError, match="Duplicate event"):
        ex.compare_all([e, e], labels, d, forecasts)
    with pytest.raises(ValueError, match="Incomplete"):
        ex.compare_all([], labels, d, forecasts)


def test_scorer_prevents_partial_and_wrong_design(tmp_path, monkeypatch):
    work = tmp_path / "train"
    out = tmp_path / "issued"
    tag = "test/fold"
    source = tmp_path / "test"
    receipt = sealed_write(work / tag / "selection/choice.json", {"ok": True})
    with pytest.raises(ValueError, match="Fitted state changed"):
        compare._predict(work, out, tag, "wrong", "parent", {})
    monkeypatch.setattr(compare, "_path", lambda path: (None, None, receipt))
    q = {"q": request()}

    def invalid(bundle, req):
        return {"methods": {}, "design": content_hash(req)}

    monkeypatch.setattr(compare.train.policy, "one", invalid)
    with pytest.raises(ValueError, match="Incomplete request"):
        compare._predict(work, out, tag, receipt["artifact_sha256"], "parent", q)
    with pytest.raises(ValueError, match="Checkpoint plan differs"):
        compare._predict(work, out, tag, receipt["artifact_sha256"], "parent", {})
    with pytest.raises(ValueError, match="distinct"):
        compare.run(work, [source], 2, 1, work)
    with pytest.raises(ValueError, match="disjoint"):
        ex.run(work, out, work / "supplement", tmp_path / "existing", [source], 2)


def test_group_completeness(tmp_path):
    with pytest.raises(ValueError, match="Incomplete selection"):
        sealed_write(tmp_path / "selections.json", {"plan": "plan", "decisions": {}})
        compare.train.check(tmp_path, {"p": {"parts": {"f": {}}}}, "plan")
