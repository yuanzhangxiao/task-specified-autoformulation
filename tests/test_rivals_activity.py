"""Numerical activity needs a separate check after structural reachability."""

import numpy as np
import pytest

from scripts.competing_hypotheses import activity, selection
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def test_reached_input_can_have_zero_fitted_effect():
    task = list(examples())[3]
    rows = data(task)
    for r in rows[::2]:
        r["inputs"]["b"] = [0.0] * 31
    pr = compile_program(task)
    f = split(task, rows, 0)
    h = next(
        x
        for x in pr.bank
        if not x.fails
        and x.choice["stock/b"] == "direct"
        and x.choice["regulator/b"] == "off"
    )
    grid = selection.solver(f)
    fit = selection.fit(h, f, grid)[0]
    pred = selection.replay(fit, h, grid, f)
    saved = {
        "arms": {"one": {"parent": fit.tag}},
        "selected": {fit.tag: selection.record(h, fit, pred, f)},
    }
    report = activity.probe(pr, f, saved)
    assert report["b"]["varied_on_fit"] is False
    assert {v["status"] for v in report["b"]["effects"][fit.tag].values()} == {"zero"}
    assert any(
        v["status"] == "active" for v in report["a"]["effects"][fit.tag].values()
    )
    saved["selected"][fit.tag]["coefficients"]["false"] = 0.1
    with pytest.raises(ArithmeticError):
        activity.probe(pr, f, saved)


def test_probe_does_not_alter_fit_or_target_values():
    task = list(examples())[8]
    f = split(task, data(task), 1)
    changed, left = activity.perturb(f, "tap", 12.0)
    for name in f.signals:
        np.testing.assert_array_equal(
            changed.signals[name][f.fit], f.signals[name][f.fit]
        )
        np.testing.assert_array_equal(
            changed.signals[name][:, left:], f.signals[name][:, left:]
        )
    assert left < len(f.time) and changed.observed is f.observed
    assert np.any(changed.signals["tap"] != f.signals["tap"])
    report = activity.probe(
        compile_program(task), f, selection.select(compile_program(task), f)
    )
    assert report["s"]["status"] == "no_supplied_variation"
    assert report["hose"]["status"] == "tested"
    assert all(
        item["level"]["maximum"] == 0 for item in report["hose"]["effects"].values()
    )


def test_unchanged_solver_grid_after_changing_an_omitted_survey():
    task = list(examples())[8]
    rows = data(task)
    for i, r in enumerate(rows):
        r["covariates"]["s"] = i / 6 + 1
    base = split(task, rows, 0)
    changed, _ = activity.perturb(base, "s", 1e5)
    p = next(h.choice for h in compile_program(task).bank if h.fails == {"exclude/s"})
    a, b = (selection.solver(f)(p) for f in (base, changed))
    for normal, shifted in zip(a, b, strict=True):
        np.testing.assert_array_equal(
            normal.values["level"][base.fit], shifted.values["level"][base.fit]
        )
