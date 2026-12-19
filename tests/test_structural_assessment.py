"""Structural exclusions use fitting events, without looking at assessment data."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import structural_assessment as sa
from scripts.fit_skip_replay import _block


def _rows(prefix):
    return [
        {
            "time": [0, 1, 2, 3],
            "trajectory_id": f"train_{prefix}{i}",
            "inputs": {"u": [0, i, 0, 0]},
            "auxiliaries": {"a": [0] * 4},
            "targets": {"y": [0, i, 2 * i, i]},
            "covariates": {},
        }
        for i in range(2)
    ]


def _spec(mode):
    sources, equation = {
        "init": (["z"], "-z"),
        "instant": (["z"], "-z"),
        "memory": (["u", "z"], "u-z"),
    }[mode]
    return {
        "graph": {
            "variable_types": {"z": "differential", "y": "algebraic"},
            "initializers": {"z": {"mode": "map", "public_initials": ["u"]}},
            "sources": {"z": sources, "y": ["u", "z"] if mode == "instant" else ["z"]},
        },
        "formula": {
            "equations": {"z": equation, "y": "u+z" if mode == "instant" else "z"},
            "initializers": {"z": "k*u"},
            "parameters": {"k": 1.0},
        },
    }


def _check(rows=None, fraction=0.01, init="observed_initial", specs=None):
    return sa.screen(
        _rows("a") if rows is None else rows,
        specs or [_spec(s) for s in ("init", "instant", "memory")],
        initialization=init,
        scales={"y": 1.0},
        fraction=fraction,
    )


def test_ongoing_influence_and_memory_are_separate_and_endpoint_can_hold_memory():
    result = _check()
    assert result["kept"] == [2]
    assert result["failures"][1] == [
        {"source": "u", "target": "y", "exclusion": "current_only"}
    ]
    assert _check(fraction=1)["kept"] == [0, 1, 2]
    assert _check(fraction=np.nextafter(1.0, 0.0).item())["kept"] == [2]
    a = _rows("a")
    a[1]["targets"]["y"] = [0, 1, 0, 0]
    assert _check(a)["kept"] == [1, 2]
    spec = _spec("memory")
    spec["graph"]["variable_types"]["y"] = "differential"
    spec["graph"]["sources"]["y"] = ["u"]
    spec["graph"]["initializers"]["y"] = {"mode": "observed_initial", "channel": "y"}
    spec["formula"]["equations"]["y"] = "u"
    assert _check(specs=[spec])["kept"] == [0]


def test_block_uncontrolled_preparation_prefix_conflict_and_wrong_scope():
    a = _rows("a")
    a[1]["inputs"]["u"] = [0, 0, 1, 0]
    res = _check(a)
    assert res["prefix_floor"] == {"y": 0.5}
    assert res["status"] == "review_preparation"
    assert _check(init="unknown")["kept"] is None
    for field, name in (("auxiliaries", "a"), ("inputs", "u"), ("targets", "y")):
        a = _rows("a")
        a[1][field][name][0] += 1
        assert len(_check(a)["kept"]) == 3
    a = _rows("a")
    a[1]["auxiliaries"]["a"][1] = 1
    assert _check(a)["kept"] == [0, 1, 2]
    bad = _spec("init")
    bad["graph"]["initializers"]["z"]["scope"] = "trajectory"
    with pytest.raises(ValueError):
        _check(specs=[bad])
    a[0]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError):
        _check(a)
    for fraction in (True, -1, np.nan):
        with pytest.raises(ValueError):
            _check(fraction=fraction)


def test_abstain_on_empty_family_preserve_prior_odds_otherwise():
    res = _check(specs=[_spec("init")])
    assert res["kept"] == []
    assert sa.assess(res, [], {}, {}) == {"status": "expand_family"}
    prior = np.log([0.5, 0.25, 0.25])
    p = sa.restrict(prior, np.array([True, False, True]))
    np.testing.assert_allclose(np.exp(p), [2 / 3, 1 / 3])
    for keep in ([False] * 3, [True], [0, 0, 1]):
        with pytest.raises(ValueError):
            sa.restrict(prior, np.array(keep))


def test_assessment_cannot_revive_a_contradiction_or_use_held_event():
    guard = _check()
    rows = _rows("b")
    # Favor the impossible graph by an arbitrary log likelihood margin on B.
    pred = {
        "claims": [{"kind": "input", "source": "u", "target": ""}],
        "targets": ["y"],
        "scales": {"y": 1.0},
        "rows": [{"truth": [v]} for v in (False, True, True)],
        "predictions": [
            [np.array(r["targets"]["y"])[:, None] + d for r in rows] for d in (0, 5, 50)
        ],
    }
    blocks = sa.rr.likelihoods(*_block(rows, pred), (sa.rr.dc.Law("exp", 0.2, 0.1),))
    snapshot = deepcopy(guard)
    out = sa.assess(guard, rows, pred, blocks)
    assert guard == snapshot
    assert out["judgments"] == ["required"]
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    arm = out["arms"]["pattern"]
    assert arm["retained_mass"] == pytest.approx(0.25)
    assert arm["path"]["full"]["probability"] == [1.0]
    assert arm["path"]["full"]["log_odds"] == [None]
    assert arm["predictive"]["8"][0]["rmse"] == pytest.approx(50)
    pred["rows"][2]["truth"] = [False]
    assert sa.assess(guard, rows, pred, blocks)["judgments"] == ["required, review fit"]
    with pytest.raises(ValueError, match="reuse"):
        sa.assess(guard, _rows("a"), pred, blocks)
    guard["kept"] = [0]
    with pytest.raises(ValueError, match="mask"):
        sa.assess(guard, rows, pred, blocks)


def test_replication_only_uses_prefix_where_other_forcings_agree():
    from scripts.run_structural_assessment import _replication

    guard = _check()
    rows = _rows("b")
    rows[1]["auxiliaries"]["a"][-1] = 1
    zero = np.zeros((4, 1))
    late = np.array([0, 0, 0, 1])[:, None]
    output = np.array([0, 1, 2, 1])[:, None]
    pred = {
        "targets": ["y"],
        "predictions": [[zero, late], [zero, zero], [zero, output]],
    }
    (result,) = _replication(rows, pred, guard)
    assert result["omissions"] == 1
    assert result["times"] == [0, 1, 2]
    assert result["kept_range"] == [2, 2]
    assert _replication(rows, pred, _check(fraction=1)) == []
    late[1] = 1
    with pytest.raises(ValueError, match="no-path"):
        _replication(rows, pred, guard)


def test_only_paths_to_the_distinguished_target_count():
    rows = _rows("a")
    graph = _spec("init")
    for r in rows:
        r["targets"]["output"] = [0] * 4
    graph["graph"]["variable_types"]["output"] = "algebraic"
    graph["graph"]["sources"]["output"] = ["u"]
    graph["formula"]["equations"]["output"] = "u"
    mask = sa.screen(
        rows,
        [graph],
        initialization="shared_causal_initialization",
        scales={"y": 1.0, "output": 1.0},
        fraction=0.01,
    )
    assert mask["status"] == "expand_family"
    assert {e["target"] for e in mask["failures"][0]} == {"y"}


def test_each_ablation_preserves_the_same_unscreened_prior_between_survivors():
    from scripts.run_structural_assessment import _ablation, _prior_scores

    rows = _rows("b")
    meta = [{"truth": x} for x in ([True, True], [True, False], [True, False])]
    pred = {
        "targets": ["y"],
        "scales": {"y": 1.0},
        "rows": meta,
        "predictions": [
            [np.array(r["targets"]["y"])[:, None] + d for r in rows] for d in (0, 3, 12)
        ],
    }
    guard = {"failures": [[], [{"source": "one"}], [{"source": "two"}]]}
    # With equal scores everywhere, conditioning on the first and third
    # retains a 2:1 weight ratio, so the mean of 0 and 12 is 4.
    blocks = {k: np.zeros((2, 1, 3, 1)) for k in sa.rr.CHOICES}
    scores = _ablation(guard, rows, pred, blocks)
    assert scores["one"]["full"] == pytest.approx([4.0, 4.0])
    assert scores["two"]["8"] == pytest.approx([1.0, 1.0])
    assert _prior_scores(pred, rows, [0, 2], "pattern")[0]["rmse"] == pytest.approx(4.0)
