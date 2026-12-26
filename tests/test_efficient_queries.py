"""Exact screening must preserve ties, domain checks and structural alternatives."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.competing_hypotheses import selection
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from scripts.efficient_assessment.fit_study import audit, evaluate
from scripts.efficient_assessment.queries import Frontier, Queries, search
from scripts.efficient_assessment.shared import Job, prepare
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def test_near_ties_are_reconsidered_and_dirty_fits_cannot_certify_clean_queries():
    q = Frontier(True)

    def make(key, e, w):
        return selection.Fit(key, 0, e, (0, 0, 1), w)

    q.visit(make("dirty", 0.1, {"x": -1.0}))
    assert not q.beaten(1.0)
    q.visit(make("a", 1.0 + 0.9e-10, {}))
    q.visit(make("b", 1.0, {}))
    assert selection.best(q.ties).key == "a"
    q.visit(make("c", 1.0 - 0.5e-10, {}))
    assert selection.best(q.ties).key == "b"
    assert not q.beaten(q.minimum + selection.TIE)


@pytest.mark.parametrize("position", [1, 3, 5])
def test_reproduces_independent_reference_queries_and_resumes_same_answers(
    position, tmp_path
):
    task = list(examples())[position]
    pr = compile_program(task)
    rows = data(task)
    f = split(task, rows, 0)
    report = evaluate(task, rows, 3, 0, tmp_path / "clock.json")
    choices = report["finalists"]["choices"]
    expected = selection.select(pr, f)
    for key, info in expected["arms"].items():
        assert choices[key + "/parent"] == info["parent"]
        for k, v in info["against"].items():
            assert choices[key + "/opponent/" + k] == v["rival"]
    changed = deepcopy(rows)
    for r in changed[1::2]:
        for v in r["targets"].values():
            v[1:] = [float("nan")] * (len(v) - 1)
    assert evaluate(task, changed, 3, 0, tmp_path / "clock.json") == report
    a = report["arms"]
    assert a["priority"]["settings"] <= a["random"]["settings"] <= a["full"]["settings"]
    if position in (3, 5):
        assert a["priority"]["settings"] < a["full"]["settings"]


def test_wrong_floor_unknown_order_and_incomplete_grid_are_rejected():
    t = next(examples())
    pr = compile_program(t)
    f = split(t, data(t), 1)
    q = Queries.compile(pr)
    work = prepare(pr, f, screen=False)
    full = search(q, pr, f, work, "full", (1, 2))
    with pytest.raises(ValueError):
        search(q, pr, f, work, "guess", (1, 2))
    work.jobs[0] = Job(0, -1, np.inf)
    with pytest.raises(ValueError):
        search(q, pr, f, work, "priority", (1, 2))
    work.jobs.pop(0)
    with pytest.raises(ArithmeticError):
        audit(full, work, full)
