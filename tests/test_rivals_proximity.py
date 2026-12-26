"""Insulation from target leakage and checks of the statistical distance bound."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.competing_hypotheses import proximity as prox
from scripts.competing_hypotheses import selection
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def trial():
    return prox.Design(
        ("feed", "path"),
        tuple(
            prox.Point(name, frozenset(keys), np.array(x, float), base, {})
            for name, keys, x, base in (
                ("yes", (), [0, 0, 0], True),
                ("omit", ("feed", "path"), [4, 0, 0], True),
                ("lose", ("path",), [0, 3, 0], True),
                ("same", ("path",), [0, 3, 0], False),
                ("closer", ("path",), [0, 1, 0], False),
                ("mirror", ("feed",), [0, 0, 0], False),
            )
        ),
    )


def test_fixed_parent_with_per_pattern_candidates():
    d = trial().retain()
    assert len(d.points) == 5
    assert d.retain().points == d.points
    a, b = prox.distances(d, 0.025, 0.8).values()
    assert not a["feed"]["alone"]
    assert b["feed"]["alone"]["distance"] == 0
    assert a["entire"]["any"]["distance"] == 3 and b["entire"]["any"]["distance"] == 0
    assert b["path"]["any"]["ties"] == ["closer"]
    assert prox.power_limit(0, 0.1, 0.025) == pytest.approx(0.025)
    assert prox.power_limit(
        3, a["entire"]["any"]["noise_limit"], 0.025
    ) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        prox.noise_limit(2, 0.4, 0.3)
    with pytest.raises(ValueError):
        prox.power_limit(-0.3, 1, 0.05)
    with pytest.raises(ValueError):
        prox.Design(("feed",), trial().points)


def test_same_choice_with_no_later_observed_targets():
    task = list(examples())[1]
    p = compile_program(task)
    rows = data(task)
    altered = deepcopy(rows)
    for r in altered[::2]:
        for values in r["targets"].values():
            values[1:] = [None] * 30
    a, b = (prox.roster(p, split(task, events, 1)) for events in (rows, altered))
    assert (
        a.points[0].name
        == selection.select(p, split(task, rows, 1))["arms"]["deletion"]["parent"]
    )
    for x, y in zip(a.points, b.points, strict=True):
        assert x.name == y.name
        np.testing.assert_array_equal(x.mean, y.mean)


@pytest.mark.parametrize("idx", [3, 4])
def test_rival_equation_has_zero_empirical_distance(idx):
    task = list(examples())[idx]
    design = prox.roster(compile_program(task), split(task, data(task), 0))
    d = prox.distances(design, 0.025, 0.8)
    assert d["expanded"]["entire"]["any"]["distance"] == 0.0
    assert d["expanded"]["mechanism/2/delayed_removal"]["alone"]["distance"] == 0.0
