"""Rivals must change equations without borrowing omitted target information."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.competing_hypotheses import routes
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from tests.test_rivals_grammar import examples


def data(task):
    rows = []
    t = np.linspace(0, 15, 31)
    for i in range(6):
        row = {"trajectory_id": f"train_{i}", "time": t.tolist()}
        for field, role in (
            ("inputs", "external_inputs"),
            ("auxiliaries", "auxiliaries"),
            ("targets", "targets"),
        ):
            row[field] = {
                k: (
                    (1 + i * 0.05) * np.sin(t * (0.25 + i * 0.04 + 0.11 * j)) + 3 + j
                ).tolist()
                for j, k in enumerate(task.names(role))
            }
        row["covariates"] = {
            s: 1.0 + 0.1 * j for j, s in enumerate(task.names("fixed_covariates"))
        }
        rows.append(row)
    return rows


@pytest.mark.parametrize("pos", [0, 1])
def test_free_prediction_and_semantic_links(pos):
    task = list(examples())[pos]
    rows = data(task)
    prog = compile_program(task)
    changed = deepcopy(rows)
    for r in changed[1::2]:
        for y in r["targets"].values():
            y[1:] = [999.0] * 30
    for h in prog.bank:
        a, b = (
            next(routes.responses(split(task, v, 0), h.choice)) for v in (rows, changed)
        )
        assert a.coefficients == b.coefficients
        for s in a.values:
            np.testing.assert_array_equal(a.values[s], b.values[s])


@pytest.mark.parametrize("idx", [3, 4])
def test_exact_alias_and_trained_regulator(idx):
    task = list(examples())[idx]
    f = split(task, data(task), 0)
    m = task.mechanisms[1]
    solver = routes.Removal(f, m)
    g = compile_program(task)
    full = next(b for b in g.bank if not b.fails and b.choice["now"] == "on")
    p = full.choice
    serial, other, parallel, supply = [
        solver.model(p | {"slow": x}, 2.0, 8.0)
        for x in ("serial", "other/a", "parallel", "supply")
    ]
    for model in [serial, other, parallel, supply]:
        model.check(f)
    for k in serial.values:
        np.testing.assert_array_equal(serial.values[k], parallel.values[k])
        if not m.measured_rate:
            np.testing.assert_array_equal(serial.values[k], supply.values[k])
    if m.measured_rate:
        assert np.max(abs(serial.values["out"] - supply.values["out"])) > 1.0e-7
    assert (
        np.max(
            abs(
                serial.values["force"][1, 1:]
                - np.asarray(data(task)[1]["targets"]["force"][1:])
            )
        )
        > 1.0e-3
    )


def test_observed_initial_is_retained_and_no_excluded_path_for_u():
    task = list(examples())[4]
    rows = data(task)
    p = next(h.choice for h in compile_program(task).bank if h.fails == {"use/b"})
    assert p["regulator/b"] == "off" and p["stock/b"] == "off"
    alt = deepcopy(rows)
    alt[1]["inputs"]["b"] = [50.0] * 31
    a, b = (
        routes.Removal(split(task, v, 0), task.mechanisms[1]).model(p, 2.0, 8.0)
        for v in (rows, alt)
    )
    for k in a.values:
        np.testing.assert_array_equal(a.values[k], b.values[k])
