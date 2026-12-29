"""The comparison must exactly match the unmodified production policy when invited."""

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm.dialogue import Dialogue
from scripts.function_comparison import diagnostic
from scripts.function_revision import policy, screen, trials
from tests.test_function_revision_exchange import answer
from tests.test_function_revision_policy import prepared


def invited(tmp_path, view, profile, verify=False):
    dialog = Dialogue(tmp_path / "language", profile, verify=verify)
    if not verify:
        plan = view.invitation(profile)
        q = tmp_path / "job.json"

        def scripted(body):
            return answer(body, {"first": "T**5", "second": "bad", "third": "sin(T)"})

        output = collect.collect(q, p.save(q, plan), tmp_path / "cache", send=scripted)
        dialog.receive(tmp_path / "cache/responses.json", output[p.SEAL])
    return view.propose(dialog)


def test_matched_fits_replay_the_original_method(tmp_path):
    from dataclasses import replace

    obj, r = prepared(lambda x: x**5)
    worker = trials.Ledger(obj, tmp_path, "one", False)
    view = diagnostic.prepare(worker, r)
    assert view.tier == "standard" and view.site is not None
    model = p.profile("gemma-4-31b-it", 1)
    control = view.library(standard=True)
    policy_a = invited(tmp_path, view, model)
    assert policy_a["selected"]["source"] == "proposal"
    assert view.library(standard=False) == control
    check = replace(worker, verify=True)
    for arm, chat in [
        (control, None),
        (policy_a, Dialogue(tmp_path / "language", model, verify=True)),
    ]:
        live = policy.revise_rate(check, r, chat)
        for k in ["selected", "language", "slots", "extra_directions", "incumbent"]:
            assert live[k] == arm[k]
        assert all(live["effort"][k] == v for k, v in arm["work"].items())
    view2 = diagnostic.prepare(check, r)
    assert invited(tmp_path, view2, model, True) == policy_a
    with pytest.raises(ValueError):
        invited(tmp_path, view2, p.profile("gemma-4-31b-it", 2), True)


def test_completed_refit_is_not_an_invitation(tmp_path):
    obj, r = prepared(lambda x: x * 0)
    worker = trials.Ledger(obj, tmp_path, "simple", False)
    view = diagnostic.prepare(worker, r)
    assert view.tier == "closed" and view.site is None
    with pytest.raises(ValueError):
        view.invitation(p.profile("gpt-oss-120b", 0))
    assert view.library(standard=True) == view.library(standard=False)


@pytest.mark.parametrize(
    "stop",
    ["no_shared_rate_evidence", "no_repeated_advantage", "unresolved_optimization"],
)
def test_extra_opportunity_preserves_original_decision(tmp_path, monkeypatch, stop):
    obj, r = prepared(lambda x: x**5)
    worker = trials.Ledger(obj, tmp_path, "conditional", False)
    if stop == "no_shared_rate_evidence":
        saved = screen.locate

        def no_site(t, e):
            _, info = saved(t, e)
            return None, info | {"selected": None}

        monkeypatch.setattr(screen, "locate", no_site)
    else:
        saved = screen.escalation

        def denied(*a, **kw):
            return saved(*a, **kw) | {"ask": False, "reason": stop}

        monkeypatch.setattr(screen, "escalation", denied)
    view = diagnostic.prepare(worker, r)
    assert view.primary["gate"]["reason"] == stop and not view.primary["gate"]["ask"]
    ordinary = policy.revise_rate(worker, r, None)
    assert view.library(standard=True)["slots"] == ordinary["slots"]
    if stop == "unresolved_optimization":
        assert view.site is None
    else:
        profile = p.profile("gpt-oss-120b", 0)
        assert view.active["evidence"]["surface"]["rows"]
        assert view.tier in {"earlier_site", "after_library"}
        assert invited(tmp_path, view, profile)["work"]["starts"] <= 7
