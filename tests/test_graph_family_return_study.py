"""Require a causal witness and keep hindsight diagnostics separate."""

import pytest

from scripts.graph_family import return_study as study


def records():
    return [
        {
            "inputs": {"driver": [0, 0, i + 1, 0, 0]},
            "time": [0, 1, 2, 3, 4],
            "targets": {"output": z},
            "trajectory_id": str(i),
            "auxiliaries": {},
            "covariates": {},
        }
        for i, z in enumerate(([-1.0, 0.8, 1.0, 1.0, 0.2], [1.0, -0.8, -1.0, 2.0, 0.5]))
    ]


def test_activity_depends_on_observed_order_only():
    obs = records()
    proof = study.observe(obs)
    assert proof["status"] == "return_path_required_for_tolerance"
    assert len(proof["reversals"]) == 1
    assert proof["reversals"][0]["time"] == 1
    assert "unavailable" in study.omissions("", obs)["omissions"]
    assert study.observe(obs[::-1])["reversals"] == proof["reversals"]
    obs[0]["inputs"]["driver"][1] = 0.001
    assert study.observe(obs)["status"] == "order_unresolved"
    obs = records()
    obs[1]["targets"]["output"][0] = -1.0
    assert study.observe(obs)["status"] == "identical_start_conflict"
    obs[0]["targets"]["output"][1] = -0.7999999999999
    assert study.observe(obs)["status"] == "order_unresolved"
    obs[0]["time"][-1] += 1
    with pytest.raises(ValueError):
        study.observe(obs)


def test_no_dropping_an_event_or_default_forcing_of_an_edit():
    menus = {"old": ["old"], "feedback": ["a", "b"]}
    fits = {
        a: {"result": {"mean": v}}
        for a, v in [("old", 1.0), ("a", 0.3), ("b", 0.2), ("p", 0.7)]
    }
    proof = study.observe(records())
    assert study.choose(fits, "p", proof, menus)["triggered"] == "b"
    proof["status"] = "order_unresolved"
    assert study.choose(fits, "p", proof, menus)["triggered"] == "p"
    fits["b"] = {"result": {"failure": "integration"}}
    assert study.choose(fits, "p", proof, menus)["feedback"] == "a"
    assert study.choose(fits, "p", proof, menus)["old"] == "p"
    with pytest.raises(ValueError):
        study.best(fits, ["b"])
