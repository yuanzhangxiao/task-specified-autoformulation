"""A complete unfamiliar packet, with real numerical checks on every surviving arm."""

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import catalogue, experiment
from scripts.model_discovery import inputs
from tests.test_model_discovery_inputs import fresh


def test_arms_match_when_same_eligibility(tmp_path, monkeypatch):
    packet, q, home = fresh(tmp_path)
    problem = inputs.load(packet, q)
    menu = catalogue.build(problem)
    # Single tiny numerical slate in this integration control.
    c = menu["arms"]["screen"]
    only = {k: c[k] for k in list(c)[:2]}
    assert len(only) == 2
    menu["arms"] = dict.fromkeys(catalogue.ARMS, only)

    def run(verify):
        return experiment.calculate(problem, home, "tag", menu, verify=verify)

    digest = run(False)
    case = p.load(home / "case.json", digest)
    assert len(case["groups"]) == 1
    assert {case["models"][k]["primary"] for k in catalogue.ARMS} == {
        case["models"]["joint"]["primary"]
    }
    assert case["models"]["joint"]["primary"] != "none"
    assert case["models"]["joint"]["work"]["calls"] <= 324
    assert set(case["models"]) == set(experiment.ALL)
    monkeypatch.setattr(
        experiment.initial.solver,
        "evaluate",
        lambda *_: pytest.fail("refitting during replay"),
    )
    assert run(True) == digest
    with pytest.raises(ValueError):
        experiment.calculate(
            problem, home, "tag", menu, arms=("unexpected",), verify=True
        )


def test_empty_slate_must_abstain_and_record_service(tmp_path):
    from scripts.feedback_paths import integrate
    from scripts.information_revision import serve, upstream

    packet, q, home = fresh(tmp_path)
    problem = inputs.load(packet, q)
    menu = catalogue.build(problem)
    menu["arms"]["screen"] = {}
    pin = experiment.calculate(problem, home, "tag", menu, arms=("screen",), full=False)
    case = p.load(home / "case.json", pin)
    route = upstream.model(home, case, "screen")
    assert route["primary"] == "none" and not route["supported"]
    f, trace = serve.answer(problem.data, route, integrate.inputs(problem.data.rows[0]))
    assert f["curve"]["fallback"] and not f["supported"] and trace[0]["id"] == "none"
