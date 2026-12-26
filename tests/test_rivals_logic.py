"""Graph implications need no assumptions about biochemical labels or time scales."""

import itertools

import pytest

from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.logic import account, analyze
from scripts.competing_hypotheses.public import coverage
from scripts.graph_release.topology import Fact, Graph
from scripts.pathway_assessment.specification import Obligation
from tests.test_rivals_grammar import examples


def statement(name, *facts):
    return Obligation(name, frozenset(Fact(*f) for f in facts))


def test_any_assignment_must_reach_endpoint():
    goal = statement("one", ("wind", "load"))
    use = statement("two", ("wind", "speed"), ("wind", "load"))
    motor = statement("three", ("speed", "load", "delayed_path"))
    assert account(goal, [goal, use, motor]) == {
        "reason": "transitive_implication",
        "premises": ["two", "three"],
    }
    assert account(goal, [goal, use]) == {
        "reason": "relaxation_only",
        "example": [("wind", "speed")],
    }
    start = statement("four", ("speed", "load", "initial"))
    assert account(goal, [goal, use, start])["reason"] == "relaxation_only"
    with pytest.raises(OverflowError):
        account(goal, [goal, use, motor], limit=1)
    with pytest.raises(ValueError):
        account(goal, [goal, Obligation("neg", goal.facts, forbid=True)])


def test_transitive_proofs_hold_in_every_small_graph():
    a, b, c = "abc"
    use = statement("use", (a, b), (a, c))
    y = statement("y", (a, b))
    link = statement("link", (c, b))
    proof = account(y, [use, link, y])
    assert proof["reason"] == "transitive_implication"
    for flags in itertools.product((0, 1), repeat=6):
        edges = frozenset(
            k
            for k, v in zip(itertools.permutations((a, b, c), 2), flags, strict=True)
            if v
        )
        implied = Graph(edges=edges).support(frozenset((a, b, c)))
        if implied & use.facts and implied & link.facts:
            assert implied & y.facts


@pytest.mark.parametrize("task", examples())
def test_each_premise_set_is_valid_in_the_executable_grammar(task):
    p = compile_program(task)
    for key, record in analyze(coverage(p)).items():
        if "premises" in record:
            assert all(
                key not in h.fails or h.fails.intersection(record["premises"])
                for h in p.bank
            )
