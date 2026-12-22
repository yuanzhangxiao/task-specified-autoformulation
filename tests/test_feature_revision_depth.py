"""Check the extra support and stopping decisions independently of family labels."""

import itertools
from statistics import fmean

import pytest

from scripts.feature_revision import depth, fit
from scripts.protected_rehearsal import search
from tests.test_protected_rehearsal_nominate import example


def _events(values):
    return {"events": {str(i): {"c": v, "other": 0} for i, v in enumerate(values)}}


def test_deletion_rule_is_exact_and_conservative_for_unshared_gains():
    for x in itertools.product([0.0, 1.0, 2.0], repeat=4):
        check = depth.removal(_events([1] * 4), _events(x))
        assert check["worst_deletion"] == pytest.approx(
            min(fmean((1 - x[j]) / 2 for j in range(4) if j != i) for i in range(4))
        )
    assert not depth.removal(_events([1]), _events([0]))["supported"]
    assert not depth.removal(_events([5, 1, 1]), _events([0, 1, 1]))["supported"]
    assert depth.removal(_events([5, 1, 1]), _events([0, 0, 1]))["supported"]
    with pytest.raises(ValueError, match="training events"):
        depth.removal(_events([1, 2]), _events([0]))


def test_second_pass_cannot_change_equations_or_fire_on_an_isolated_miss(tmp_path):
    s, grid, proof, start, _ = example("direct")
    check, coarse = fit.replay(s, start["model"], grid)
    info, other = depth._refit(
        s,
        proof,
        search.Search(s, tmp_path, "job", grid),
        coarse,
        start | {"route": None, "target": None},
        [check["report"]] * 2,
        coarse,
    )
    assert not info["search"]["slots"] and other is None


def test_additional_work_charged_even_when_second_attempt_fails():
    selected = {"mode": "refit", "rule": {"choice": "a"}}
    decision = {"selected": selected, "slots": ["q"], "work": {"calls": 2}}
    prior = {
        "artifact_sha256": "f",
        "decisions": {depth.SOURCE: decision},
        "choices": {},
    }
    extra = {
        "source": "f",
        "first": "a",
        "following": None,
        "search": {"slots": ["q"], "work": {"calls": 3}, "selected": None},
    }
    added = depth.attach(prior, extra)["decisions"]
    assert added[depth.SUPPORTED]["work"]["calls"] == 2
    assert added[depth.SECOND]["work"]["calls"] == 5
    assert added[depth.SECOND]["selected"] == selected
    assert set(prior["decisions"]) == {depth.SOURCE}
    with pytest.raises(ValueError, match="first repair"):
        depth.attach(prior, extra | {"first": "b"})
