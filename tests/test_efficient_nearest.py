"""The same closest alternatives must be found under lower bound ordering."""

from copy import deepcopy

import pytest

from scripts.competing_hypotheses import grammar, numerics, proximity
from scripts.efficient_assessment import nearest, nearest_study
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


@pytest.mark.parametrize("pos", [0, 1, 2, 3, 4, 5, 8])
def test_design_matches_previous_exact_search(pos):
    task = list(examples())[pos]
    pr = grammar.compile_program(task)
    rows = data(task)
    d = proximity.roster(pr, numerics.split(task, rows, 0))
    expected = nearest_study.signature(d)
    changed = deepcopy(rows)
    for row in changed[1::2]:
        for v in row["targets"].values():
            v[1:] = [-1e9] * (len(v) - 1)
    for order in ("random", "priority"):
        f = numerics.split(task, changed, 0)
        out = nearest.build(pr, f, order, (16, 0))
        assert nearest_study.signature(out.design) == expected
        assert nearest_study.audit(pr, f, out)["settings"] > 0
    if pos == 3:
        i = next(i for i, h in enumerate(pr.bank) if h.fails)
        out.floors[i] = 1.0e20
        with pytest.raises(ArithmeticError, match="certificate"):
            nearest_study.audit(pr, f, out)


def test_study_detects_motion_in_a_single_forecast(tmp_path):
    t = next(examples())
    result = nearest_study.evaluate(t, data(t), 0, 1, tmp_path / "timing.json")
    a = {"tasks": {"n": [result]}, "config": {"method": "fixed"}}
    b = deepcopy(a)
    assert nearest_study.verify(a, b) > 1
    b["tasks"]["n"][0]["menu"][0]["prediction"] = "unverified"
    with pytest.raises(ValueError, match="Changed forecast"):
        nearest_study.verify(a, b)
