"""Synthetic schedule and scoring boundaries. No benchmark holdout reads."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import deploy, validation_packet


def fake():
    roles = {
        "targets": ["x"],
        "external_inputs": ["a"],
        "auxiliaries": [],
        "fixed_covariates": [],
    }
    brief = SimpleNamespace(
        task=SimpleNamespace(domains={"x": "nonnegative"}, roles=roles)
    )
    q = {
        "time": [0, 1],
        "inputs": {"a": [0.0, 1.0]},
        "initial": {"x": 2.0},
        "covariates": {},
        "auxiliaries": {},
    }
    batch = [{"slot": str(i), "schedule": deepcopy(q)} for i in range(4)]
    ans = [
        {"slot": str(i), "event": str(i), "targets": {"x": [2.0, float(i)]}}
        for i in range(4)
    ]
    return (
        brief,
        {"packet": "p", "batch": batch},
        {"packet": "p", "phase": "validation", "answers": ans},
    )


def test_no_answer_fields_and_distinct_complete_requests():
    brief, packet, truth = fake()
    deploy.check_questions(brief, "p", packet)
    validation_packet.check_answers(packet, truth)
    for bad in (
        {"targets": {"x": [2, 3]}},
        {"phase": "val"},
        {"trajectory_id": "a"},
        {"time": [0, 0]},
        {"time": [0, float("nan")]},
        {"initial": {"x": -2.0}},
    ):
        changed = deepcopy(packet)
        changed["batch"][1]["schedule"].update(bad)
        with pytest.raises(ValueError):
            deploy.check_questions(brief, "p", changed)
    packet["batch"][2]["slot"] = "0"
    with pytest.raises(ValueError):
        deploy.check_questions(brief, "p", packet)


@pytest.mark.parametrize(
    "update",
    [
        {"event": "1"},
        {"slot": "2"},
        {"targets": {"z": [2.0, 1.0]}},
        {"targets": {"x": [2.0, True]}},
        {"targets": {"x": [3.0, 1.0]}},
        {"targets": {"x": [2.0]}},
        {"targets": {"x": [2.0, float("inf")]}},
    ],
)
def test_bad_observations_refused(update):
    _, requests, truth = fake()
    truth["answers"][0].update(update)
    with pytest.raises(ValueError):
        validation_packet.check_answers(requests, truth)


def test_select_descriptors_before_simulation():
    events = [
        SimpleNamespace(split=s, event_id=f"{s}{i}")
        for i in range(4)
        for s in ("validation", "other")
    ]
    chosen = validation_packet.checked_events(events)
    assert len(chosen) == 4 and all(e.split == "validation" for e in chosen)
    with pytest.raises(ValueError):
        validation_packet.checked_events(events[1:])


@pytest.mark.parametrize("backup", [False, True])
def test_fallback_is_labeled_and_gives_no_scientific_credit(monkeypatch, backup):
    b, p, _ = fake()
    q = p["batch"][0]["schedule"]
    choices = {k: {"key": "alt", "supported": True} for k in ("one", "two")}
    record = {"records": {"alt": {}}, "settings": {}, "choices": choices}
    parent = {
        "predicted": {"x": [2.0, 2.4]},
        "fallback": backup,
        "design": ids.content_hash(q),
    }
    seen = []

    def failure(*args):
        seen.append(len(args))
        return None, {"issues": ["overflow"]}

    monkeypatch.setattr(deploy.issue, "simulate", failure)
    out = deploy.answer(b, record, q, parent)
    assert seen == [4]
    value = out["forecasts"]["one"]
    assert value["served"] == ("persistence" if backup else "parent")
    assert value["curve"]["fallback"] and not value["supported"]
    assert value["curve"]["targets"]["x"][-1] == (2.0 if backup else 2.4)
    answers = {str(i): deepcopy(out) for i in range(4)}
    validation_packet.check_predictions(p, answers, list(choices))
    answers["1"]["forecasts"]["one"]["supported"] = True
    with pytest.raises(ValueError, match="fallback"):
        validation_packet.check_predictions(p, answers, list(choices))


def test_enforce_prediction_clock_and_replay_single_curve():
    b, p, _ = fake()
    q = p["batch"][0]["schedule"]
    choices = {"selected": {"key": "parent", "supported": True}}
    item = {"choices": choices}
    par = {
        "predicted": {"x": [2.0, 1.0]},
        "fallback": False,
        "design": ids.content_hash(q),
    }
    result = deploy.answer(b, item, q, par)
    answer = result["forecasts"]["selected"]
    assert answer["supported"] and not answer["curve"]["fallback"]
    all_answers = {str(i): deepcopy(result) for i in range(4)}
    all_answers["0"]["forecasts"]["selected"]["curve"]["time"] = [0.0, 1.1]
    with pytest.raises(ValueError, match="Clock"):
        validation_packet.check_predictions(p, all_answers, list(choices))
    with pytest.raises(ValueError):
        deploy.answer(b, item, q, par | {"design": "unrelated"})
