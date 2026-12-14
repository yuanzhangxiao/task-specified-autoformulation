"""Training-only controls for a nested lag on existing insulin drivers."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import response_memory as memory
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.feature_refit import FeatureSearch
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.revision_feasibility import removals
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.staged_topology import content_hash
from scripts.run_revision_search import prepare


def _case():
    contract = {
        "mode": "system",
        "targets": ["Gp", "I"],
        "target_domains": {"Gp": "nonnegative", "I": "nonnegative"},
        "auxiliaries": ["Gt"],
        "external_inputs": ["meal", "u"],
        "requirements": [{"id": "meal_path", "text": "A meal drives Gp"}],
        "required_paths": [
            {
                "source": "meal",
                "target": "Gp",
                "kind": "path",
                "requirement_id": "meal_path",
            }
        ],
        "directions": [{"kind": "causal_response", "source": "meal"}],
        "initialization_mode": "shared_causal_initialization",
    }
    graph = {
        "variable_types": dict.fromkeys(["Gp", "I", "autoM0"], "differential"),
        "sources": {
            "Gp": ["meal"],
            "I": ["I", "autoM0", "Gp", "Gt", "u"],
            "autoM0": ["I", "autoM0"],
        },
        "initializers": {
            "Gp": {"mode": "observed_initial", "channel": "Gp"},
            "I": {"mode": "observed_initial", "channel": "I"},
            "autoM0": {"mode": "map", "public_initials": ["I"], "state_initials": []},
        },
    }
    formula = {
        "equations": {
            "Gp": "meal",
            "I": "exp(r)/3*(max(0,5+2*(p*((Gp-7)/2)"
            "+tissue*((Gt-4)/3)+m*autoM0+q*autoM0**2))-I)+g*u",
            "autoM0": "((I-3)/2-autoM0)/2",
        },
        "initializers": {"autoM0": "(I-3)/2"},
        "parameters": {"r": 0.0, "g": 0.2, "p": 0.3, "tissue": 0.2, "m": 0.1, "q": 0.1},
    }
    spec = {
        "graph": graph,
        "formula": formula,
        "family": "pilot",
        "revision": {
            "driver": "u",
            "target": "I",
            "equation": "I",
            "form": "direct",
            "free": ["g"],
        },
        "evidence": {
            "assignments": [],
            "memory_drivers": {"autoM0": "I"},
            "screen_by_target": {"I": {"terms": [*memory.SOURCES, "autoM0^2"]}},
        },
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2],
            "covariates": {},
            "targets": {"I": [5, 6 + i, 7 + i], "Gp": [8, 9, 10]},
            "auxiliaries": {"Gt": [10, 11, 12]},
            "inputs": {"meal": [0, 1, 0], "u": [0, i, 0]},
        }
        for i in (0, 1)
    ]
    item = {
        "spec": spec,
        "driver": "u",
        "target": "I",
        "support": analyze_support(contract, spec, rows),
        "pairs": schedule_pairs(rows, "u"),
    }
    fit = {
        "parameters": formula["parameters"],
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(formula),
    }
    return (contract, item, rows), {
        "fit_ids": [r["trajectory_id"] for r in rows],
        "fit": fit,
    }


@pytest.mark.parametrize(
    ("source", "initial"), [("Gp", 0.5), ("Gt", 2.0), ("autoM0", 1.0)]
)
def test_nested_start_matches_original_under_recorded_and_removed_input(
    source, initial
):
    case = _case()
    baseline = deepcopy(case)
    new, derived = memory.child(case, source, 12.0)
    assert case == baseline
    spec = new[1]["spec"]
    fit = derived["fit"]
    assert fit["graph_sha256"] == content_hash(spec["graph"])
    assert fit["formula_sha256"] == content_hash(spec["formula"])
    assert fit["parameters"] == memory.extend(baseline[1]["fit"]["parameters"], 12.0)
    assert memory.STATE not in fit["effective_sources"]["I"]
    old, obj = (prepare(*c, 100) for c in (case[0], new))
    assert identify(obj).scale == identify(old).scale

    def rollout(o, gain=None):
        e = o.engine
        records = e.records + [e.model.record(r) for r in removals(o)]
        x = e.start.copy()
        if gain is not None:
            x[e.keys.index(memory.GAIN)] = gain
        return e.model.run(records, x)

    for (ref, _), (new_y, new_x), (changed, _) in zip(
        rollout(old), rollout(obj), rollout(obj, 0.2), strict=True
    ):
        np.testing.assert_array_equal(ref, new_y)
        assert new_x[obj.engine.model.states.index(memory.STATE), 0] == pytest.approx(
            initial
        )
        assert not np.array_equal(changed, ref)
    model = FeatureSearch(
        obj.engine,
        fit["parameters"],
        dict.fromkeys(derived["fit_ids"], 1.0),
        lambda e: e[1],
        obj.low,
        obj.high,
    )
    memory.bound(model)
    pos = obj.engine.keys.index(memory.RATE)
    assert np.exp(-model.decode(model.lo)[pos]) == pytest.approx(180.0)
    assert np.exp(-model.decode(model.hi)[pos]) == pytest.approx(2.0)


def test_incompatible_and_ambiguous_sources_fail_closed():
    case = _case()
    with pytest.raises(ValueError, match="Unsupported response"):
        memory.child(case, "u", 10.0)
    with pytest.raises(ValueError, match="collision"):
        memory.extend({memory.GAIN: 0.0}, 10.0)
    for duration in (0, 1, 181, np.nan):
        with pytest.raises(ValueError, match="outside"):
            memory.extend({}, duration)
    with pytest.raises(ValueError, match="exactly one"):
        memory._drive("max(0,1+2*(p*autoM0+q*autoM0))", "autoM0", {"p": 1, "q": 2})
    case[1]["fit_ids"].reverse()
    with pytest.raises(ValueError, match="parent graph"):
        memory.child(case, "Gt", 10.0)
