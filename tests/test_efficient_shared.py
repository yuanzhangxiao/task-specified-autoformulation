"""Check each reachable setting against the original prediction routine."""

import numpy as np
import pytest

from scripts.competing_hypotheses import selection
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from scripts.efficient_assessment.shared import prepare
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


@pytest.mark.parametrize("position", [0, 1, 2, 3, 4, 5, 6, 8])
def test_forwards_are_unchanged_and_floors_conservative(position):
    task = list(examples())[position]
    program = compile_program(task)
    f = split(task, data(task), 1)
    work = prepare(program, f, screen=True)
    reference = selection.solver(f)
    stride = max(len(program.bank) // 7, 1)
    sampled = {
        i: list(reference(h.choice))
        for i, h in enumerate(program.bank)
        if i % stride == 0 or not i
    }
    hits = set()
    for job in work.jobs:
        if job.graph not in sampled:
            continue
        for j, p in enumerate(work.predict(job), start=max(0, job.index)):
            assert (job.graph, j) not in hits
            hits.add((job.graph, j))
            want = sampled[job.graph][j]
            assert p.coefficients == want.coefficients and p.rates == want.rates
            for k, v in want.values.items():
                np.testing.assert_array_equal(p.values[k], v)
            assert 0 <= job.floor <= want.fit_score(f) + 1e-13
    assert len(hits) == sum(map(len, sampled.values()))
    assert bool(work.blocks) == (position in (0, 1, 3, 4, 5, 6))
    f.project = lambda x, y, b, r: b
    assert not prepare(program, f, screen=True).blocks


def test_unrelated_roles_are_not_transferred():
    a, b = list(examples())[3:5]
    with pytest.raises(ValueError):
        prepare(compile_program(a), split(b, data(b), 1), screen=True)
