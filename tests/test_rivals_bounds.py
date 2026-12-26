"""The same coefficient-free observations should constrain every competitor."""

import pytest

from scripts.competing_hypotheses import bounds, grammar
from tests.test_pathway_crossing import pair
from tests.test_rivals_grammar import examples


def test_drop_memory_after_return_forces_late_error():
    p = grammar.compile_program(next(examples()))
    b = bounds.frontier(p, pair())
    assert b["assumption_floor"] == 0
    name = "mechanism/1/memory"
    assert b["requirements"][name]["largest_absolute"]["y"] == pytest.approx(2)
    assert b["panels"]["deletion"][name]["only_violates_this"] is None
    a = b["panels"]["expanded"][name]
    assert a["only_violates_this"]["fraction"] == pytest.approx(1 / 3)
    assert a["satisfying"]["fraction"] == 0


def test_do_not_assume_a_common_start_when_starts_differ():
    p = grammar.compile_program(next(examples()))
    rows = pair()
    rows[0]["targets"]["y"][0] = 1.0
    b = bounds.frontier(p, rows)
    assert all(x["fraction"] == 0 for x in b["limits"].values())


def test_identical_controls_only_flag_the_assumptions():
    p = grammar.compile_program(next(examples()))
    rows = pair()
    rows[1]["inputs"]["u"] = [0] * 6
    b = bounds.frontier(p, rows)
    assert b["assumption_floor"] == pytest.approx(1 / 3)
    assert all(x["fraction"] == 0 for x in b["limits"].values())
    assert not b["witnesses"]
