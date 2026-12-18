"""Admissible proposals, exact controls, simulation guards and frozen selection."""

import numpy as np
import pytest
from scipy.special import gammainc

from autoformalism.expressions.diagnostics import ModelValidationError
from scripts import deg_ode_checks as checks
from scripts import deg_ode_family as family
from scripts import deg_ode_reference as data
from scripts import deg_ode_search as search
from scripts import deg_simulation as sim


def test_family_and_syntax_guards():
    options = family.propose()
    assert len(options) == len({(x.cap, x.closure) for x in options}) == 36
    for spec in options:
        g, f = family.construct(spec)
        assert len(g["initializers"]) == spec.cap + 1
        assert set(f["parameters"]) <= set(family.LIMITS)
    for expression in ("unknown+q", "open(q)", "q.__class__"):
        with pytest.raises((ValueError, ModelValidationError)):
            family.bind({"q": expression}, {"q": "1"}, {})
    with pytest.raises(ValueError):
        family.Proposal(cap=5, closure="plain")
    with pytest.raises(ValueError):
        family.row(sim.FIXED, 0)


@pytest.mark.parametrize("mechanism", ["plain", "range", "both", "full"])
def test_neutral_exact_tail_and_no_mutation(mechanism):
    spec = family.Proposal(cap=4, closure=mechanism)
    pars = family.construct(spec)[1]["parameters"]
    curves = search.predict(spec, pars, (sim.NEUTRAL, sim.Scenario("none", mutation=0)))
    u = np.array(family.row(sim.NEUTRAL).inputs["mutation"])
    integral = np.r_[0.0, np.cumsum((u[:-1] + u[1:]) / 8)][::4]
    expected = gammainc(np.arange(1, 5), integral[:, None])
    np.testing.assert_allclose(curves[0], expected, atol=1e-9)
    np.testing.assert_array_equal(curves[1], 0)
    with pytest.raises(ValueError, match="bounds"):
        search.predict(spec, pars | {"hit": -1}, (sim.FIXED,))


def test_signed_fitness_distance_and_input_guards():
    spec = family.Proposal(cap=4, closure="range")
    params = family.construct(spec)[1]["parameters"]
    cases = (sim.SHIFT, sim.Scenario("large", capacity=50000))
    result = search.predict(spec, params, cases)
    assert (np.diff(result, axis=-1) <= 1e-10).all()
    assert result[0, 5, 0] > result[0, 30, 0]
    assert result[1, 80, 3] > result[0, 80, 3]
    assert family.row(sim.SHIFT).targets == {}
    with pytest.raises(ValueError, match="development"):
        search.cohort("challenge")


def test_fixed_parsimony_and_known_thresholds():
    one = {"validation": 2.11, "params": {"a": 1}, "spec": {"cap": 4}}
    two = {"validation": 2.0, "params": {"a": 1, "b": 2}, "spec": {"cap": 4}}
    assert search.choose([two, one]) == one
    assert search.choose([one | {"validation": 2.16}, two]) == two
    y = np.zeros((1, 101, 4))
    y[0, 25:, 0] = 0.2
    report = checks.summary(np.stack([y, y], axis=1), y, (sim.FIXED,))
    assert report["rmse"] == 0 and report["settings"]["fixed"]["ode"] == [
        25,
        None,
        None,
        None,
    ]
    with pytest.raises(ValueError):
        checks.summary(np.zeros((2, 2, 101, 4)), y, (sim.SHIFT,))


def test_archived_reference_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setitem(data.SIZES, "fit", 1)
    scenario = data.PANELS["fit"][0]
    with pytest.raises(ValueError, match="Unsealed"):
        data.read("fit", scenario)

    def synthetic(model, seed, years, *, founder):
        return np.tile([300, 3, 1, 0, 0], (years + 1, 1))

    monkeypatch.setattr(sim, "simulate", synthetic)
    data.generate(("fit", scenario))
    data.generate(("fit", scenario))
    assert data.read("fit", scenario)[0, 100, 0] == 0.01
    data.path("fit", scenario).write_text("changed")
    with pytest.raises(ValueError, match="Conflicting"):
        data.read("fit", scenario)
