"""Numerical and structural checks on the typed alternatives."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.competing_hypotheses import process
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


@pytest.mark.parametrize(
    "pos,solver",
    [
        (2, process.Feedback),
        (5, process.Balance),
        (6, process.Balance),
        (7, process.Storage),
        (8, process.Storage),
    ],
)
def test_alternatives_obey_initial_values_without_using_later_measurements(pos, solver):
    task = list(examples())[pos]
    program = compile_program(task)
    rows = data(task)
    changed = deepcopy(rows)
    for r in changed[1::2]:
        for x in r["targets"].values():
            x[1:] = [-1e20] * 30
    left, right = (split(task, v, 0) for v in (rows, changed))
    a, b = (solver(f, task.mechanisms[0]) for f in (left, right))
    selected = [h.choice for h in program.bank]
    if pos == 6:
        selected = selected[::71] + selected[-1:]
    for p in selected:
        one, two = (next(s.candidates(p)) for s in (a, b))
        one.check(left)
        assert one.coefficients == two.coefficients
        for y in one.values:
            np.testing.assert_array_equal(one.values[y], two.values[y])


@pytest.mark.parametrize("pos,solver", [(2, process.Feedback), (7, process.Storage)])
def test_integration_stability(pos, solver):
    task = list(examples())[pos]
    p = next(h.choice for h in compile_program(task).bank if not h.fails)
    f = split(task, data(task), 1)
    a, b = (solver(f, task.mechanisms[0], refine=j) for j in (1, 2))
    for one, two in zip(a.candidates(p), b.candidates(p), strict=True):
        for y in one.values:
            np.testing.assert_allclose(
                one.values[y], two.values[y], rtol=1.0e-4, atol=1.0e-4
            )


def test_no_spurious_rate_when_outlet_disabled_or_when_signal_constant():
    task = list(examples())[8]
    pr = compile_program(task)
    disabled = next(
        h
        for h in pr.bank
        if h.choice["outlet"] == "blocked" and h.choice["extra/s"] == "on"
    )
    assert ("s", "level") not in disabled.graph.edges
    p = dict.fromkeys(disabled.choice, "off") | {"outlet": "threshold"}
    f = split(task, data(task), 0)
    z = process.Storage(f, task.mechanisms[0])
    a, b = (next(z.candidates(v)) for v in (p, p | {"extra/s": "on"}))
    assert f.scale("s") == 1.0
    np.testing.assert_array_equal(a.values["level"], b.values["level"])


def test_integration_checks_dimensions():
    with pytest.raises(ValueError):
        process.integrate(
            np.arange(2), np.ones((1, 3, 1)), np.zeros((1, 1)), lambda x, y: y
        )
