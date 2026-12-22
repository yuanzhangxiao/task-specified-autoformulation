"""The extra depth comparison cannot bypass the second coefficient pass."""

import pytest

from scripts.feature_revision import second_edit as extra
from scripts.feature_revision import select


def _slot(i, mode, objective):
    name = select.tag(i, mode, objective)
    return {
        "mode": mode,
        "objective": objective,
        "tag": name,
        "calls": 36,
        "integrations": 1,
        "extra": 0,
        "audits": [
            {
                "gains": {"focal": int(mode == "term"), "complete": i + 1},
                "violations": [],
                "nmse": 0.25,
                "rule": {"choice": name},
                "cost": [0],
            }
        ],
    }


def test_reuses_prior_refits_and_pays_at_most_six_more_attempts():
    groups = [{"misses": 4, "route": {}, "term": {}} for _ in range(5)]
    prior = select.decide(groups, _slot, 1, "refit")
    actual = []

    def build(tag, group, mode, objective):
        actual.append(tag)
        return _slot(int(tag.split("-")[1]), mode, objective)

    row = extra._trials(groups, prior, build)
    assert row["calls"] == 216
    assert row["extra"] == actual[3:]
    assert row["winner"]["index"] == 2
    assert row["winner"]["mode"] == "term"
    assert len(actual) == len(set(actual)) == 9
    with pytest.raises(ValueError, match="Changed previous"):
        extra._trials(groups, prior | {"slots": []}, build)
    with pytest.raises(ValueError, match="Cannot continue"):
        extra._trials(groups, prior | {"selected": {"x": 1}}, build)


def test_do_not_reopen_a_previous_decision_or_a_failed_first_pass():
    assert extra._available({"first": None}) == "no_supported_first"
    q = {"first": "x", "search": {"selected": {"mode": "refit"}}}
    assert extra._available(q) == "prior_decision"
    q["search"]["selected"] = None
    assert extra._available(q) == "eligible"
    with pytest.raises(ValueError):
        extra.extend(None, None, None, "../full", 1)


def test_singleton_does_not_trigger_more_work():
    groups = [{"misses": 1, "term": {}}]
    prior = select.decide(groups, _slot, 0, "refit")
    payload = extra._trials(groups, prior, lambda *_: pytest.fail("Unexpected work"))
    assert payload == {"winner": None, "calls": 0, "extra": []}


@pytest.mark.parametrize("kind", ["retained", "loses_original", "unsupported"])
def test_assess_new_gain_against_both_previous_fits(monkeypatch, kind):
    rule = {"model": {"terms": [{}]}}
    chosen = {"mode": "term", "rule": rule}
    payload = {"rule": rule, "report": {"nmse": 0.08}}
    initial, coarse = {"coarse": "initial"}, {"coarse": "first"}
    old, first = {"fine": "initial"}, {"fine": "first"}
    references = [old, first]
    monkeypatch.setattr(extra.cohort, "_check_cost", lambda *a: None)
    monkeypatch.setattr(extra.policy, "cost", lambda rule: [0, 0, 2])
    monkeypatch.setattr(extra.experiment, "_inspect", lambda *a: payload)
    monkeypatch.setattr(extra.experiment, "_bind", lambda *a: object())
    support = {"fine": {"supported": True}, "check": {"supported": True}}
    monkeypatch.setattr(
        extra.depth,
        "_screen",
        lambda *a: (
            {"review": {"report": payload["report"]}},
            {"coarse": "new"},
            support,
        ),
    )
    monkeypatch.setattr(
        extra.depth,
        "removal",
        lambda a, b: {"supported": not (a is initial and kind == "unsupported")},
    )
    monkeypatch.setattr(
        extra.features,
        "guard",
        lambda a, b: ["lost"] if a is old and kind == "loses_original" else [],
    )
    row = extra._check(
        None, None, None, None, references, initial, coarse, None, chosen
    )
    assert (row["model"] == payload) == (kind == "retained")
    assert (not row["reasons"]) == (kind == "retained")
