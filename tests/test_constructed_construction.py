"""A common constructor searches arbitrary roles, without a case identifier."""

from dataclasses import replace
from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from scripts.constructed_assessment import construction, models, task
from scripts.graph_release import construct
from scripts.graph_release.topology import Fact
from scripts.ordered_assessment import bank
from tests.test_constructed_task import packet


def search(p, expanded=True, background=""):
    cfg = task.settings()
    t = task.prepare(p, cfg, background=background)
    return construction.search_bank(
        t, cfg, expanded=expanded, cuts=construct.compile_evidence(t.rule, t.rows)
    )


@pytest.mark.parametrize("query", [0, 1, 2])
@pytest.mark.parametrize("memory", [False, True])
def test_complete_search_finds_all_rivals(query, memory):
    data = packet(query, memory=memory)
    menu, stats = search(data)
    assert stats["search"] in {"certified", "exhausted"}
    assert {x.label for x in menu} == set("NCH")
    assert max(menu, key=lambda x: x.logweight).label == ("H" if memory else "C")
    assert len(menu) == 9
    assert max(x.detail["cost"] for x in menu) <= 7
    assert max(len(x.detail["terms"]) for x in menu) <= 3
    for x in menu:
        assert x.label == models.label(x.law.support, f"x{query}", "y")
        assert x.detail["equations"]
    assert np.exp(models.masses(menu)).sum() == pytest.approx(1.0)
    assert len(models.leaders(menu)) == 3
    changed = packet(query, memory=memory)
    changed["b"]["x"][2][0][1] += 1.1
    alt, log = search(changed)
    assert [m.detail for m in alt] == [m.detail for m in menu]
    assert log == stats


def test_unrelated_background_clause_always_survives():
    a, _ = search(
        packet(),
        False,
        background="x2 must affect y through memory. x0 cannot affect y.",
    )
    assert a
    for m in a:
        assert Fact("x2", "y", "memory") in m.law.support
        assert Fact("x0", "y") not in m.law.support


def test_inactive_training_input_is_a_bank_gap_not_evidence():
    q = packet()
    for x in q["a"]["x"]:
        x[q["query"]] = [0.0] * len(q["time"])
    menu, _ = search(q)
    assert {x.label for x in menu} == {"N"}


def test_graph_density_and_complexity_agree_with_brute_force():
    t = task.prepare(packet(), task.settings())
    cfg = task.settings() | {"width": 6, "terms": 2, "representatives": 80}
    cuts = construct.compile_evidence(t.rule, t.rows)
    menu, audit = construction.search_bank(t, cfg, expanded=True, cuts=cuts)
    assert audit["fit_counts"]["considered"] == 1 + 6 + comb(6, 2)
    dt = tuple(construction.basis.Term.parse(k) for k in audit["menu"])
    x = task.features(t, dt, train=True)
    cols = tuple(i for k in range(3) for i in combinations(range(6), k))
    assert len(menu) == len(cols) - audit["fit_counts"].get("degenerate", 0)
    for m in menu:
        j = tuple(dt.index(construction.basis.Term.parse(t)) for t in m.detail["terms"])
        xx = x[:, j] * cfg["prior_sd_units"]
        a = t.a
        ref = multivariate_normal.logpdf(
            a, cov=np.eye(len(a)) + xx @ xx.T
        ) - multivariate_normal.logpdf(a, cov=np.eye(len(a)))
        assert m.detail["log_fit"] == pytest.approx(ref, abs=1.0e-8)
    assert len(construction.dense(t, cfg)) == 3


def test_forecast_bank_has_no_empty_or_duplicate_ambiguity():
    t = task.prepare(packet(), task.settings())
    a, b = (models.reference(t, m) for m in ("small", "broad"))
    assert len(models.combine(a, b)) == 6
    assert not models.combine((), b)
    assert sum(np.exp(r.logweight) for r in models.combine(a, b)[:3]) == pytest.approx(
        0.5
    )
    with pytest.raises(ValueError):
        models.normalize(a + a)
    with pytest.raises(ValueError):
        replace(a[0], label="unknown")
    with pytest.raises(ValueError):
        models.label(frozenset([Fact("x1", "y", "memory")]), "x1", "y")
    for name in bank.CLASSES:
        assert any(x.label == name for x in b)
