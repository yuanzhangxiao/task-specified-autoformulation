"""Check scope selection independent of signal spelling or measurement units."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.equation_scopes import describe
from autoformalism.staged_topology import content_hash
from tests.test_coupled_blocks import _case


def _bind(spec, fit):
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    fit.update(
        formula_sha256=content_hash(formula),
        graph_sha256=content_hash(graph),
        effective_sources=solver._effective_sources(graph, formula, fit["parameters"]),
    )


def test_blocks_follow_actual_mask_and_exclude_all_initializer_coordinates():
    spec, fit, free, _ = _case()
    free.remove("decay")
    before = deepcopy((spec, fit, free))
    result = describe(spec, fit, free)
    assert before == (spec, fit, free)
    assert result == describe(spec, fit, free[::-1])
    assert result["status"] == "ready"
    assert result["initial"] == ["seed"]  # also used in the meter equation
    assert result["fixed"] == ["decay"]
    equations = result["equations"]
    assert equations["meter"]["role"] == "observed_dynamics"
    assert equations["meter"]["keys"] == ["inlet"]
    assert equations["display"]["role"] == "observed_algebraic"
    assert equations["display"]["keys"] == ["base", "other", "slope"]
    assert equations["relay"]["role"] == "latent_dynamics"
    assert equations["relay"]["targets"] == ["display"]
    assert equations["relay"]["sources"] == ["drive"]
    (shared,) = result["shared"]
    assert shared["owners"] == ["display", "meter"]
    assert shared["keys"] == ["common"]
    assert shared["paths"] == {
        "alarm": ["meter", "alarm"],
        "display": ["display"],
        "meter": ["meter"],
    }
    groups = [*equations.values(), shared]
    assert sorted(k for g in groups for k in g["keys"]) == sorted(set(free) - {"seed"})
    json.dumps(result, allow_nan=False)


def test_transitive_feedback_and_inactive_paths_change_with_the_fit():
    spec, fit, free, _ = _case()
    graph, formula = spec["graph"], spec["formula"]
    graph["variable_types"]["buffer"] = "algebraic"
    graph["sources"].update(buffer=["display"], meter=["drive", "meter", "buffer"])
    formula["equations"]["buffer"] = "base*display"
    formula["equations"]["meter"] += " + buffer"
    _bind(spec, fit)
    scopes = describe(spec, fit, free)["equations"]
    assert scopes["buffer"]["role"] == "latent_algebraic"
    assert scopes["buffer"]["keys"] == []  # base is now shared
    assert scopes["relay"]["paths"]["alarm"] == [
        "relay",
        "display",
        "buffer",
        "meter",
        "alarm",
    ]
    assert scopes["buffer"]["cycle"] == ["buffer", "display", "meter"]
    assert scopes["relay"]["cycle"] == []
    assert scopes["alarm"]["targets"] == ["alarm"]

    fit["parameters"]["slope"] = 0.0
    assert describe(spec, fit, free)["status"] == "withheld"
    _bind(spec, fit)
    revised = describe(spec, fit, free)["equations"]
    assert revised["display"]["inactive_sources"] == ["meter"]
    assert revised["display"]["active_sources"] == ["relay"]
    assert revised["meter"]["cycle"] == ["meter"]
    assert revised["meter"]["possible_cycle"] == scopes["meter"]["cycle"]
    assert revised["meter"]["targets"] == ["alarm", "meter"]
    assert revised["meter"]["possible_targets"] == ["alarm", "display", "meter"]
    assert revised["meter"]["possible_paths"]["display"] == ["meter", "display"]
    assert revised["relay"]["paths"] == scopes["relay"]["paths"]


def test_no_free_coordinates_cannot_reactivate_edges_or_imply_support():
    spec, fit, _, _ = _case(other=0.0)
    result = describe(spec, fit, [])
    assert result["fixed"] == sorted(fit["parameters"])
    assert not result["shared"]
    assert all(not q["keys"] for q in result["equations"].values())
    relay = result["equations"]["relay"]
    assert relay["targets"] == []
    assert relay["possible_targets"] == ["display"]


@pytest.mark.parametrize(
    "damage",
    [
        lambda spec, fit, free: fit.update(scales={}),
        lambda spec, fit, free: fit["scales"].update(meter=0),
        lambda spec, fit, free: fit["scales"].update(hallucinated=1),
        lambda spec, fit, free: free.append("seed"),
        lambda spec, fit, free: free.append("missing"),
        lambda spec, fit, free: fit.update(status="unfinished"),
        lambda spec, fit, free: fit.update(graph_sha256="stale"),
        lambda spec, fit, free: fit["parameters"].update(common=float("nan")),
        lambda spec, fit, free: fit["effective_sources"].update(display=["relay"]),
        lambda spec, fit, free: spec["formula"]["equations"].update(relay="f(drive)"),
    ],
)
def test_withhold_inconsistent_inputs(damage):
    spec, fit, free, _ = _case()
    damage(spec, fit, free)
    result = describe(spec, fit, free)
    assert result["status"] == "withheld"
    assert result["reason"]
    assert not result["equations"] and not result["shared"]
