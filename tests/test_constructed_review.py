"""Calibration and probability reports have different failure conditions."""

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.constructed_assessment import models, review, task
from scripts.ordered_assessment import bank, exchange
from tests.test_constructed_task import packet


def test_exact_whole_event_assignments_against_previous_code():
    cfg = task.settings() | {"working_family": "broad", "exact_through": 1}
    t = task.prepare(packet(), cfg)
    m = bank.Bank.prepare(t.d, "broad")
    compare = exchange.OrderTest.prepare(m, cfg)
    g = compare.groups
    assert g.size == 16
    rng = np.random.default_rng(38)
    orders = g.orders(cfg, rng)
    menu = models.reference(t, "broad")
    for _ in range(4):
        b = rng.normal(size=len(menu[0].law.mu))
        old = compare.compare(b, *m.issue(t.a), orders)
        now = review.permutation(menu, b, g, orders, cfg["alpha"])
        assert now["depth"] == old["permutation"]
        assert now["rank"] == old["rank"]
        assert now["history_rank"] == old["history_rank"]
        assert now["allocations"] <= 10
        assert review.permutation(menu[:2], b, g, orders, cfg["alpha"])["depth"] <= 1
        assert review.permutation(menu, b, g, orders[:16], cfg["alpha"])["depth"] == 0


def test_compatibility_distinct_from_response_evidence():
    cfg = task.settings()
    t = task.prepare(packet(), cfg)
    menu = models.reference(t, "small")
    b = menu[2].law.mu
    ok, pre, post = review.weights(menu, b, (5, 2), cfg)
    assert ok["withhold"] == []
    assert ok["span"]["p"] == pytest.approx(1.0)
    assert sum(ok["posterior_graphs"].values()) == pytest.approx(1)
    marg = bank.Bank.prepare(t.d, "small").audit(t.a, b)[0]
    assert post == pytest.approx(marg, abs=1e-9)
    assert review.answer({"depth": 0}, ok)["prob"] == pytest.approx(np.exp(post))
    h = review.hypotheses(1, pre, post, True, "foo", "bar")
    q = h["questions"]["influence_forbidden"]
    assert q["driver"] == "foo" and q["required_responses"] == ["bar"]
    assert q["proposal"] == [["C", "H"]]
    assert q["reading_evidence"][0]["log_bf_b"] == pytest.approx(
        post[0] - logsumexp(post[1:]) - pre[0] + logsumexp(pre[1:])
    )
    assert review.weights(menu, b, (5, 0), cfg)[0]["withhold"] == [
        "no_history_contrast"
    ]
    warn, *_ = review.weights(menu, b + 9.0, (5, 2), cfg)
    assert "family_or_noise_warning" in warn["withhold"]
    assert review.answer({"depth": 2}, warn) == {
        "keep": ["H"],
        "prob": None,
        "reason": "history, family_or_noise_warning",
    }


def test_empty_and_incomplete_are_not_false_exclusions():
    cfg = task.settings()
    t = task.prepare(packet(), cfg)
    menu = models.reference(t, "broad")
    b = menu[2].law.mu
    for roster in ((), menu[1:]):
        w, pre, post = review.weights(roster, b, (5, 2), cfg)
        assert w["withhold"] and w["cut"] == 0
        a = review.answer({"depth": 0}, w)
        assert a["keep"] == list("NCH") and a["prob"] is None
        assert (
            len(review.hypotheses(0, pre, post, False, t.source, t.target)["questions"])
            == 5
        )
    with pytest.raises(ValueError):
        review.answer({"depth": 3})
