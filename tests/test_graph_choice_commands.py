"""The optional training comparison cannot switch models after seeing an outcome."""

from copy import deepcopy

import pytest

from scripts.graph_choice import commands
from scripts.orion_nested import model as nested


def model(nmse):
    return {
        "optimizer": {
            "selection": {
                "risk": nmse,
                "nmse": nmse,
                "command_change": 0.0,
                "plateau_penalty": 0.0,
            }
        }
    }


def test_only_active_signed_feedback():
    stage = {
        "roles": {"contract": {"family": "feedback"}},
        "order": ["oscillator"],
        "oscillator": "available",
    }
    data = ({"decision": stage, "stable": model(0.5)}, None, {"name": "cycle"})
    assert commands.eligible(data) == "whole"
    stage["order"] = ["feedback"]
    data[-1]["name"] = None
    stage["oscillator"] = "incompatible_signed_dynamics"
    assert commands.eligible(data) is None
    stage["oscillator"] = "Need sustained oscillation evidence at constant command"
    assert commands.eligible(data) == "segments"
    stage["roles"]["contract"] = None
    assert commands.eligible(data) is None


def test_compare_cannot_select_incomplete_or_changed_family():
    models = {"v3": model(1.0), "v4": model(2.0)}
    assert commands.rank(models, None)["use"] == "v3"
    groups = {
        "one": {"loss": {"v3": 3.0, "v4": 0.1}},
        "two": {"loss": {"v3": 0.0, "v4": 1.0}},
    }
    risks = {"v3": 1.0, "v4": 2.0}
    d = {
        "groups": groups,
        "models": models,
        "risks": risks,
        "selection": nested.select(groups, risks),
    }
    rank = commands.rank(models, d)
    assert rank["nested"] == rank["use"] == "v4" and rank["risk"] == "v3"
    broken = deepcopy(d)
    broken["selection"]["nested"] = "v3"
    with pytest.raises(ValueError, match="changed"):
        commands.rank(models, broken)
    groups["two"]["loss"]["v4"] = None
    d["selection"] = nested.select(groups, risks)
    assert commands.rank(models, d)["use"] == "v3"
    groups["one"]["loss"]["v3"] = None
    d["selection"] = nested.select(groups, risks)
    q = commands.rank(models, d)
    assert q["nested"] is None and q["use"] == "v3"
    assert (
        commands.rank({"v3": {"failure": "bad"}, "v4": model(3.0)}, None)["use"] == "v4"
    )


def test_keep_earlier_graph_and_numerical_fallback(monkeypatch):
    good = {"status": "forecast", "predicted": {"y": [0.0, 1.0]}}
    old = {"methods": {"selected": "base"}, "attempts": {"base": good}}
    req = {"time": [0.0, 1.0], "initial": {"y": 0.0}}
    d = {"models": {"v3": model(0.5), "v4": model(0.1)}, "use": "v3", "risk": "v4"}

    def issue(model, request, k):
        if k == "v3":
            raise ValueError("Simulation failed")
        return {"y": [0.0, 2.0]}

    monkeypatch.setattr(nested, "issue", issue)
    out = commands.apply(deepcopy(old), d, req, {"y": "unrestricted"})
    assert out["methods"] == {"selected": "cycle", "before_commands": "base"}
    assert out["command_fallback"]
    d["models"]["v4"] = {"failure": "infeasible"}
    d["risk"] = "v3"
    assert commands.apply(deepcopy(old), d, req, {})["methods"]["selected"] == "base"
    assert (
        commands.apply(deepcopy(old), {"use": None}, req, {})["methods"]["selected"]
        == "base"
    )


def test_incomplete_design_and_outer_failures_do_not_spend_fits(monkeypatch, tmp_path):
    from scripts.graph_choice import refit

    outer = {"v3": {"model": model(0.4)}, "v4": {"model": model(0.2)}}
    monkeypatch.setattr(refit.cold, "fit", lambda *a: pytest.fail("unexpected refit"))

    def fail(*a):
        raise ValueError("Need three varying command groups")

    monkeypatch.setattr(refit.design, "design", fail)
    assert refit.compare(tmp_path, [], outer) == (
        None,
        "Need three varying command groups",
    )

    def corrupt(*a):
        raise ValueError("Bad input")

    monkeypatch.setattr(refit.design, "design", corrupt)
    with pytest.raises(ValueError, match="Bad input"):
        refit.compare(tmp_path, [], outer)
    outer["v4"]["model"] = {"failure": "bad endpoint"}
    assert refit.compare(tmp_path, [], outer) == (None, "incomplete_outer_pair")


def test_only_approved_segment_path(monkeypatch, tmp_path):
    from scripts.graph_choice import refit

    monkeypatch.setattr(refit.design, "evidence", lambda r: None)
    assert refit.endpoints(tmp_path, "segments", None, []) is None
    with pytest.raises(ValueError, match="Ineligible"):
        refit.endpoints(tmp_path, "wrong", None, [])


@pytest.mark.parametrize("changed", ["ranking", "model", "plan"])
def test_forecast_uses_verified_training_choice(monkeypatch, tmp_path, changed):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.graph_release import locks

    parent = {"artifact_sha256": "xyz", "model": model(0.2), "name": "cycle"}
    base = {
        "decision": {
            "roles": {"contract": {"family": "feedback"}},
            "order": ["oscillator"],
        },
        "stable": model(0.4),
    }
    data = (base, None, parent)
    folder = tmp_path / commands.FOLDER
    folder.mkdir()
    monkeypatch.setattr(commands, "identity", lambda: {"version": "test"})
    token = locks.pin(folder, {"parent": "xyz"}, commands.identity())
    models = {"v3": base["stable"], "v4": parent["model"]}
    choice = {
        **commands.rank(models, None),
        "comparison": None,
        "models": models,
        "mode": "whole",
    }
    if changed == "ranking":
        choice["use"] = "v3"
    elif changed == "model":
        parent["model"] = model(0.91)
    else:
        token = "changed"
    sealed_write(
        folder / "decision.json",
        {"plan": token, "choice": choice, "training_only": True},
    )
    with pytest.raises(ValueError, match=r"selected|differs|Invalid"):
        commands.read(tmp_path, data)
