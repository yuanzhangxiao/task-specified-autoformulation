"""Whole-specification evidence under shared observations and alias graphs."""

import numpy as np
import pytest

from scripts.graph_release.bayes import Branch, Claim
from scripts.graph_release.topology import Fact
from scripts.pathway_assessment.inference import compare
from scripts.pathway_assessment.questions import (
    Decision,
    evaluate,
    failure_sets,
    summarize,
)


def _bank():
    lag = Fact("a", "b", "delayed_path")
    path = Fact("u", "g")
    alt = Fact("v", "g")
    means = [1, 1, 0, -1]
    bank = tuple(
        Branch(str(i), frozenset(facts), np.array([means[i]]), np.empty((1, 0)))
        for i, facts in enumerate([(lag, path), (alt,), (lag,), ()])
    )
    clauses = {
        "delay": Claim((frozenset([lag]),)),
        "path": Claim((frozenset([path, alt]),)),
        "no_path": Claim(forbidden=frozenset([path])),
    }
    return bank, clauses


def test_joint_keeps_the_correlation_and_counts_aliases_only_once():
    bank, clauses = _bank()
    labels = evaluate(bank, clauses)
    assert labels.pop("no_path") == (False, True, True, True)
    result = compare(bank, [[0.5]], probabilities=[7, 1, 2, np.e * 10], alpha=0.025)
    r = summarize(result, labels)
    assert r.entire.labels == (True, False, False, False)
    assert r.entire.status[0] == Decision.OPEN
    assert r.components["delay"].conditional[0] == pytest.approx(0.45)
    assert r.components["path"].conditional[0] == pytest.approx(0.40)
    assert r.entire.conditional[0] == pytest.approx(0.35)
    assert r.entire.lower[0] == 0
    assert r.entire.upper[0] == pytest.approx(0.40)
    assert r.entire.log_bayes_factor[0] == pytest.approx(
        np.log((7 / 13) / (7 / (3 + np.e * 10)))
    )
    p = result.reweight([1, 7, 2, np.e * 10])
    assert p[0, 0] == pytest.approx(0.05)
    assert p[0, :2].sum() == pytest.approx(r.entire.upper[0])
    groups = failure_sets(result, r, 0)
    assert groups[0]["failed"] == ["delay", "path"]
    assert groups[0]["mass"] == pytest.approx(0.5)
    assert sum(item["mass"] for item in groups) == pytest.approx(1)


def test_joint_bounds_come_from_whole_rows():
    bank, _ = _bank()
    result = compare(bank, [[0.5]], probabilities=[1] * 4, alpha=0.025)
    r = summarize(
        result, {"a": (True, False, False, False), "b": (False, True, True, True)}
    )
    assert r.components["a"].upper[0] > 0 and r.components["b"].upper[0] > 0
    assert r.entire.status[0] == Decision.UNTESTED
    assert r.entire.upper[0] == 0
    assert r.entire.readout(0)["probability"] is None


def test_unknown_is_never_silently_omitted():
    bank, _ = _bank()
    result = compare(bank, [[1], [-3]], probabilities=[1] * 4, alpha=0.05)
    r = summarize(result, {"a": (True, True, False, False), "b": (None,) * 4})
    assert r.components["b"].status[0] == Decision.UNTESTED
    assert r.entire.conditional is None
    assert r.entire.lower[0] == 0
    assert r.entire.upper[0] == pytest.approx(r.components["a"].conditional[0])
    assert r.entire.status.tolist() == [Decision.OPEN, Decision.CHALLENGE]
    with pytest.raises(ValueError, match="Unassessed"):
        failure_sets(result, r, 0)


def test_menu_assumption_and_misspecification_flags():
    bank, _ = _bank()
    result = compare(bank, [[1], [3.2], [100]], probabilities=[1] * 4, alpha=0.05)
    labels = {"included": (True,) * 4, "path": (True, True, False, False)}
    r = summarize(result, labels)
    assert r.assumed == ("included",)
    assert r.entire.status.tolist() == [Decision.OPEN, Decision.SUPPORT, Decision.EMPTY]
    assert r.components["included"].status[0] == Decision.UNTESTED
    assert r.entire.readout(2) == {
        "decision": "no_family_survives",
        "probability": None,
        "range": None,
    }
    assert failure_sets(result, r, 2) == []


@pytest.mark.parametrize("bad", [{}, {"a": (True,)}, {"x": (1,) * 4}])
def test_malformed_truth_profiles(bad):
    result = compare(_bank()[0], [[1]], probabilities=[1] * 4, alpha=0.025)
    with pytest.raises(ValueError):
        summarize(result, bad)
