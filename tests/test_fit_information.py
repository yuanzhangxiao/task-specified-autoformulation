"""Small joint parameter / hidden initial value controls for the selected fit."""

import json

import pytest

from autoformalism.research.fit_information import assess
from autoformalism.research.staged_fit_search import Search


def _example(*, equation="a*u + z", levels=(0, 1), fixed=(), y0=1, feedback=False):
    params = {"a": 1.0, "z0": 2.0}
    spec = {
        "graph": {
            "variable_types": {"y": "differential", "z": "differential"},
            "sources": {"y": ["u", "z"] + (["y"] if feedback else []), "z": []},
            "initializers": {
                "y": {"mode": "observed_initial", "channel": "y"},
                "z": {"mode": "shared"},
            },
        },
        "formula": {
            "equations": {"y": equation, "z": "0"},
            "parameters": params,
            "initializers": {"z": "z0"},
        },
        "evidence": {},
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2],
            "inputs": {"u": [u, u, u]},
            "targets": {"y": [y0, 3, 5]},
            "auxiliaries": {},
            "covariates": {},
        }
        for i, u in enumerate(levels)
    ]
    return Search(
        {"target_domains": {"y": "nonnegative"}},
        spec,
        rows,
        {"unused_inputs": [], "fixed": {k: params[k] for k in fixed}},
        seed=0,
    )


def test_joint_free_coordinates_and_rare_event_are_reproducible():
    engine = _example()
    point = {"a": 3, "z0": 1}
    model = engine.model
    report = assess(engine, point)
    assert report == assess(engine, point)
    assert engine.model is model and engine.substeps == 2
    assert report["status"] == "locally_constrained"
    assert report["calls"] == 14
    assert report["sensitivity"]["rank"] == 2
    assert report["sensitivity"]["units"] == [3, 2]
    assert report["initializer_parameters"] == ["z0"]
    assert report["concentrated"] == {"a": {"event": "train_1", "fraction": 1.0}}
    json.dumps(report, allow_nan=False)


def test_joint_compensation_and_fixed_coordinates():
    point = {"a": 1, "z0": 2}
    report = assess(_example(levels=(1, 1)), point)
    assert report["status"] == "weak"
    assert report["sensitivity"]["rank"] == 1
    assert min(report["sensitivity"]["column_norms"]) > 0.1
    engine = _example(levels=(1, 1), fixed=("z0",))
    report = assess(engine, point)
    assert report["status"] == "locally_constrained"
    assert report["sensitivity"]["parameters"] == ["a"]
    assert report["initializer_parameters"] == []
    assert report["calls"] == 8
    with pytest.raises(ValueError, match="fixed"):
        assess(engine, {"a": 1, "z0": 3})
    with pytest.raises(ValueError, match="complete"):
        assess(engine, {"a": 1})
    report = assess(_example(fixed=("a", "z0")), point)
    assert report["status"] == "fixed"
    assert report["calls"] == 0


@pytest.mark.parametrize(
    "equation, z0, reason",
    [
        ("abs(a)*u + z", 2, "unstable_derivative:a"),
        ("a*u + z", 0, "sampled_domain"),
        ("a*u + z", 1e19, "numerical_failure"),
    ],
)
def test_withhold_rank_for_kinks_or_invalid_trials(equation, z0, reason):
    engine = _example(equation=equation, y0=0)
    report = assess(engine, {"a": 0, "z0": z0})
    assert report["status"] == "unresolved"
    assert reason in report["reasons"]
    assert report["sensitivity"] is None
    assert 0 < report["calls"] <= 14
    json.dumps(report, allow_nan=False)


def test_exactly_matching_center_can_hide_unresolved_derivative():
    engine = _example(equation="a*u + z + 5*(y-1)", feedback=True)
    report = assess(engine, {"a": 0, "z0": 0})
    assert report["grid_gap"] == 0
    assert report["agreement"]["a"]["grid_gap"] > 1
    assert report["status"] == "unresolved"
    assert report["sensitivity"] is None
    report = assess(engine, {"a": 1, "z0": 1})
    assert report["reasons"] == ["grid_disagreement"]
    assert report["calls"] == 2


def test_nonzero_full_rank_can_still_be_too_small_to_resolve():
    engine = _example(levels=(0, 1e-9), fixed=("z0",))
    report = assess(engine, {"a": 1, "z0": 2})
    assert report["sensitivity"]["rank"] == 1
    assert report["status"] == "weak"
    assert report["reasons"] == ["weak_direction_at_numerical_resolution"]
    assert not report["concentrated"]
