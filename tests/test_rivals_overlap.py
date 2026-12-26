"""A failed graph search and a logical implication have different meanings."""

import pytest

from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.overlap import forced_by
from scripts.graph_release.topology import Fact
from scripts.pathway_assessment.specification import Obligation
from tests.test_rivals_grammar import examples


def test_disjunction_requires_all_options_to_be_accounted_for():
    broad = Obligation("input", frozenset({Fact("X", "A", "memory"), Fact("X", "B")}))
    y = Obligation("one", frozenset({Fact("X", "A")}))
    z = Obligation("ban", frozenset({Fact("X", "B")}), forbid=True)
    assert not forced_by(y, [y, broad])
    assert forced_by(y, [y, broad, z]) == ("input", "ban")
    assert not forced_by(broad, [broad, y, z])
    path = Obligation(
        "delay", frozenset({Fact("X", "A", "delayed_path")}), extra_semantics=True
    )
    assert forced_by(y, [y, path]) == ("delay",)
    assert not forced_by(path, [path, y])


def test_no_more_than_the_coverage_of_the_bans():
    all_ = Obligation("none", frozenset({Fact("x", "a"), Fact("x", "b")}), forbid=True)
    some = Obligation(
        "memory", frozenset({Fact("x", "a", "delayed_path")}), forbid=True
    )
    start = Obligation("start", frozenset({Fact("x", "a", "initial")}), forbid=True)
    assert forced_by(some, [all_, some]) == ("none",)
    assert not forced_by(all_, [all_, some])
    assert not forced_by(start, [all_, some, start])


@pytest.mark.parametrize("task", examples())
def test_each_implication_is_true_in_every_generated_graph(task):
    p = compile_program(task)
    for rule in p.requirements:
        premise = forced_by(rule, p.requirements)
        if premise:
            assert all(
                rule.key not in h.fails or h.fails.intersection(premise) for h in p.bank
            )
