"""Reproduce selection, issue without outcomes, and detect stale decisions."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import audit
from scripts.graph_gains import revision as r
from scripts.shape_response import criteria
from tests.test_graph_gains_local import setup


def arguments():
    model, rows, c, _ = setup()
    y = r.dynamics.simulate(model, [inputs(row) for row in rows])
    prior = criteria.stage(rows, y, c["scales"], c["driver"], c["domains"])
    c["extra"] = model["graph"]["external"]
    proposal = {
        "model": model,
        "audit": audit.check(c, model),
        "metrics": criteria.report(prior),
    }
    option = {
        "trials": {"old": proposal},
        "choices": {"protected": "old"},
        "contract": c,
    }
    selected = {
        "name": "compact",
        "review": {"accept": True},
        "public": "digest",
        "model": model,
    }
    return option, selected, rows


def test_new_forecasts_preserve_reference_and_resume(tmp_path, monkeypatch):
    option, selected, rows = arguments()
    result = r.refine(tmp_path, option, selected, rows)
    digest = result["artifact_sha256"]
    assert result["training_only"] and result["choice"] == "driver-0-dynamic"
    assert r.load(tmp_path, digest) == result
    curves = [r.issue_one(result, inputs(x)) for x in rows]
    why = result["choice"]
    for name, series in curves[1]["attempts"]["parent"]["predicted"].items():
        np.testing.assert_allclose(
            series, curves[1]["attempts"][why]["predicted"][name], atol=1e-12, rtol=0
        )
    assert curves[0]["selected"] == why and not curves[0]["fallback"]
    pred = r.alternative(
        result, result["attempts"][why], [inputs(rows[0])], independent=True
    )[0]
    actual = curves[0]["attempts"][why]["predicted"]
    for k in actual:
        np.testing.assert_allclose(actual[k], pred[k], atol=1e-5)
    monkeypatch.setattr(r.local, "attempt", lambda *_: pytest.fail("repeat fit"))
    assert r.refine(tmp_path, option, selected, rows) == result
    with pytest.raises(ValueError, match="decision"):
        r.load(tmp_path, "bad")
    with pytest.raises(ValueError, match="frozen artifact differs"):
        r.refine(tmp_path, option, selected | {"public": "new"}, rows)
    fake = deepcopy(result["attempts"][why])
    fake["point"][0] += 0.1
    with pytest.raises(ValueError):
        r.alternative(result, fake, [inputs(rows[0])])

    def fail(*a):
        raise ArithmeticError("Bad integration")

    monkeypatch.setattr(r, "alternative", fail)
    prediction = r.issue_one(result, inputs(rows[0]))
    assert prediction["fallback"] and prediction["selected"] == "parent"


def test_checks_parents(tmp_path):
    option, selected, rows = arguments()
    with pytest.raises(ValueError, match="selected"):
        r.refine(tmp_path, option, selected | {"name": None}, rows)
    with pytest.raises(ValueError, match="Different parent"):
        r.refine(tmp_path, option, selected | {"model": {}}, rows)
    rows[0]["targets"]["q"][2] += 0.1
    with pytest.raises(ValueError, match="replay"):
        r.refine(tmp_path, option, selected, rows)


def test_saved_resolution_and_exact_protection(tmp_path, monkeypatch):
    option, selected, rows = arguments()
    receipt = r.refine(tmp_path, option, selected, rows, protect=True)
    trial = receipt["attempts"][receipt["choice"]]
    trial["evidence"]["mesh"][-1]["factor"] = 8
    uses = []
    real = r.solver.Solver

    def log(*args, **kwargs):
        uses.append(kwargs["factor"])
        return real(*args, **kwargs)

    monkeypatch.setattr(r.solver, "Solver", log)
    events = [inputs(row) for row in rows]
    values = r.alternative(receipt, trial, events)
    assert uses == [8]
    prior = r.dynamics.simulate(selected["model"], events)
    assert values[1] == prior[1]
    assert values[0] != prior[0]
