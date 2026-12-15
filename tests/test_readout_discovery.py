"""Check automatic structure search with renamed, manufactured training graphs."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import readout_discovery as d
from autoformalism.research.staged_fit_search import Search
from scripts import discover_readout as pilot

pytest.importorskip("casadi")


def engine(product=True, nuisance="distractor"):
    equations = {
        "ramp": "slope",
        "old": "0.2*(ramp-old)",
        "stock": "0.01*old",
        "out": f"offset + a + abs(b)*old + c*signal + z*{nuisance} + w*stock",
    }
    kinds = {k: "algebraic" if k == "out" else "differential" for k in equations}
    graph = {
        "variable_types": kinds,
        "sources": {
            "ramp": ["slope"],
            "old": ["ramp", "old"],
            "stock": ["old"],
            "out": ["offset", "old", "signal", nuisance, "stock"],
        },
        "initializers": {
            "ramp": {"mode": "observed_initial", "channel": "ramp"},
            "stock": {"mode": "observed_initial", "channel": "stock"},
            "old": {"mode": "map", "public_initials": ["ramp"], "state_initials": []},
        },
    }
    spec = {
        "graph": graph,
        "formula": {
            "equations": equations,
            "parameters": dict.fromkeys("abczw", 1.0),
            "initializers": {"old": "ramp"},
        },
        "evidence": {
            "offsets": {"out": "offset"},
            "memory_drivers": {"old": "ramp"},
            "assignments": [{"requirement_id": "delay", "memory_states": ["old"]}],
        },
    }
    rule = {
        "id": "delay",
        "kind": "delayed_action",
        "driver": "ramp",
        "source": "ramp",
        "target": "out",
        "sign_basis": "Positive delayed effect",
        "expected_sign": 1,
        "readout": "output",
    }
    contract = {
        "directions": [rule],
        "target_domains": dict.fromkeys(["ramp", "out", "stock"], "nonnegative"),
    }
    rows = []
    for i, slope in enumerate((0.1, 0.25, 0.4)):
        t = np.arange(13.0)
        signal = 2 + np.cos(t + i)
        lag = 1 + slope * (t - 2 + 2 * np.exp(-t / 2))
        obs = 1.2 + (2 * lag * signal if product else 2 * lag + 0.5 * signal)
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "targets": {
                    "out": obs.tolist(),
                    "ramp": (1 + t * slope).tolist(),
                    "stock": (2 + t**2).tolist(),
                },
                "inputs": {"slope": [slope] * len(t)},
                "auxiliaries": {
                    "offset": [1.0] * len(t),
                    "signal": signal.tolist(),
                    nuisance: (3 + np.sin(1.5 * t + i)).tolist(),
                },
                "covariates": {},
            }
        )
    return Search(contract, spec, rows, {"unused_inputs": [], "fixed": {}}, 100)


@pytest.mark.parametrize("product", [True, False])
def test_generated_menu_recovers_additive_and_interaction(product):
    e = engine(product)
    snapshot = deepcopy(e.spec)
    ctx = d.context(e)
    assert ctx.neighbours == ("distractor", "signal", "stock")
    r = d.screen(e, e.formula["parameters"], [], np.ones(3))
    key = d.choose([r["eligible"]])
    assert key == ("responseLag*signal" if product else "responseLag+signal")
    best = r["eligible"][key]
    assert best["nmse"] < 1e-16 and best["tau"] == 2
    assert [x["key"] for x in pilot.stability([r])] == [key] * 3
    child, point = d.materialize(e, e.formula["parameters"], r, key)
    check = Search(e.contract, child, e.train, {"unused_inputs": [], "fixed": {}}, 100)
    check.set_resolution(16)
    curves = check.model.run(check.records, check.vector(point))
    for (v, _), row in zip(curves, e.rows, strict=True):
        np.testing.assert_allclose(
            v[check.names.index("out")], row.targets["out"], atol=1e-8
        )
    assert snapshot == e.spec
    assert child["graph"]["sources"]["out"] == ["offset", d.LAG, "signal"]
    assert child["graph"]["sources"]["stock"] == ["old"]
    assert set(point).isdisjoint(ctx.old_keys)
    r["eligible"][key]["terms"] = [["unknown"]]
    with pytest.raises(ValueError, match="support"):
        d.materialize(e, e.formula["parameters"], r, key)


def test_generated_states_not_observations_in_product_features():
    e = engine()
    data = next(
        d._simulations(e, d.context(e), e.formula["parameters"], [], [2.0], None)
    )[1]
    assert data["stock"][12] < 3
    assert e.rows[0].targets["stock"][-1] > 100
    assert max(data["signal"]) == 3


def test_rejects_unbound_memory_wrong_sign_leakage_and_name_collisions():
    e = engine()
    e.spec["evidence"]["assignments"] *= 2
    with pytest.raises(ValueError, match="Ambiguous"):
        d.context(e)
    e = engine()
    e.contract["directions"][0]["expected_sign"] = -1
    with pytest.raises(ValueError, match="positive"):
        d.context(e)
    with pytest.raises(ValueError, match="Unsupported"):
        d.context(engine(nuisance=d.LAG))
    e = engine()
    other = e.rows[0].model_copy(update={"trajectory_id": "validation_002"})
    with pytest.raises(ValueError, match="training"):
        d.screen(e, e.formula["parameters"], [other], np.ones(3))
    with pytest.raises(ValueError, match="budgets"):
        d.screen(e, e.formula["parameters"], [], np.ones(2))
    with pytest.raises(ValueError, match="full-panel"):
        d.screen(e, e.formula["parameters"], [], np.ones(3), initial=0.3)
    with pytest.raises(ValueError, match="vector"):
        d.screen(e, {}, [], np.ones(3))


def test_omitted_labels_cannot_choose_fold_terms_gains_or_lag():
    e = engine()
    before = d.screen(e, e.formula["parameters"], [], np.ones(3))
    e.obs[e.names.index("out"), :13] += 1000
    after = d.screen(e, e.formula["parameters"], [], np.ones(3))
    old, new = (r["folds"][0]["profiles"] for r in (before, after))
    assert old.keys() == new.keys()
    for key in old:
        for k in ("gains", "tau", "nmse"):
            assert old[key][k] == new[key][k]
        assert old[key]["per_event"][0] != new[key]["per_event"][0]


def test_group_translates_whole_schedule_and_keeps_relative_delays():
    rows = engine().rows
    events = [
        r.model_copy(update={"inputs": {"a": a, "b": b}})
        for r, (a, b) in zip(
            rows,
            [([1, 0, 0], [0, 2, 0]), ([0, 1, 0], [0, 0, 2]), ([1, 0, 0], [0, 0, 2])],
            strict=True,
        )
    ]
    assert d.groups(events) == [[0, 1], [2]]


def test_minimax_and_simplicity_require_common_support():
    short = {"terms": [["h"]], "nmse": 1.04}
    long = {"terms": [["h"], ["a"]], "nmse": 1.0}
    assert d.choose([{"x": short, "y": long}, {"x": short, "y": long}]) == "x"
    assert (
        d.choose([{"x": short, "y": long}, {"x": short | {"nmse": 2.0}, "y": long}])
        == "y"
    )
    assert d.choose([{"x": short}, {"y": long}]) is None


def test_guarded_profile_can_rescue_a_rejected_least_squares_solution():
    # Two normalized events prefer different intercepts, with a common positive slope.
    block = np.column_stack((np.ones(4), np.arange(4)))
    design = np.vstack([block, block])
    y = np.array([[0, 3, 5, 7], [0, 5, 7, 9]], float)
    caps = np.array([0.25, 4.0])
    best = [{}]
    stats = {"retried": 0, "unresolved": 0}
    d._profile(
        design,
        y,
        1.0,
        np.zeros(8),
        ((d.LAG,),),
        4.0,
        [np.ones(2, bool)],
        caps,
        best,
        stats,
    )
    row = best[0][d.LAG]
    assert row["gains"] == pytest.approx([1.5, 2.0], abs=1e-7)
    assert row["per_event"] == pytest.approx([0.25, 2.25])
    assert stats == {"retried": 1, "unresolved": 0}


def test_term_removals_allow_reselection_and_keep_missing_alternatives_explicit():
    table = {
        "both": {"terms": [["h", "a"], ["h", "b"]], "nmse": 0.1},
        "a": {"terms": [["h", "a"]], "nmse": 1.0},
    }
    assert pilot.exclusions([table, table], "both") == {
        "h*a": {"key": None, "nmse": []},
        "h*b": {"key": "a", "nmse": [1.0, 1.0]},
    }
    assert pilot.shortlist([table]) == {
        "any": "both",
        "products": "both",
        "additive": None,
    }
    with pytest.raises(ValueError, match="rosters"):
        pilot.stability([{"ids": ["train_000"]}, {"ids": ["train_001"]}])


def test_shared_order_is_an_optional_full_training_diagnostic():
    e = engine()
    with pytest.raises(ValueError, match="full-panel"):
        d.screen(e, e.formula["parameters"], [], np.ones(3), initial=1.0)
    r = d.screen(
        e,
        e.formula["parameters"],
        [],
        np.ones(3),
        initial=1.0,
        omit_groups=False,
        ordered=True,
    )
    key = d.choose([r["ordered"]])
    assert key == "responseLag*signal"
    spec, _ = d.materialize(
        e, e.formula["parameters"], r | {"eligible": r["ordered"]}, key
    )
    assert spec["graph"]["initializers"][d.LAG]["public_initials"] == []
    assert r["folds"] == []
