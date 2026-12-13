"""Training-only controls for constrained and matched-response refits."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import revision_search as search
from autoformalism.research.common_input_revision import schedule_pairs
from scripts import run_revision_search as runner


def _case():
    spec = {
        "formula": {
            "parameters": {"base": -3, "gain": 3},
            "equations": {"y": "gain*u", "d": "2*base+y+b"},
            "initializers": {},
        },
        "graph": {
            "sources": {"y": ["u"], "d": ["b", "y"]},
            "variable_types": {"y": "differential", "d": "algebraic"},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "evidence": {"offsets": {"d": "b"}},
        "revision": {"driver": "u", "target": "y", "free": ["gain"], "form": "direct"},
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "inputs": {"u": [0, i, 0]},
            "time": [0, 1, 2],
            "covariates": {},
            "auxiliaries": {"b": [1, 1, 1]},
            "targets": {"y": [0, i, 2 * i], "d": [1, 1, 1]},
        }
        for i in (0, 1)
    ]
    engine = search.Search(
        {"target_domains": {"y": "nonnegative", "d": "nonnegative"}},
        spec,
        rows,
        {"fixed": {}, "unused_inputs": []},
        100,
    )
    item = {"driver": "u", "target": "y", "pairs": schedule_pairs(rows, "u")}
    return engine, item


@pytest.mark.parametrize("bad", ["shared", "feedback", "nonlinear", "initial"])
def test_exclusive_intercept_only(bad):
    e, _ = _case()
    spec = deepcopy(e.spec)
    assert search.intercept(spec, "d") == ("base", 2)
    formula = spec["formula"]
    if bad == "shared":
        formula["equations"]["y"] += " + base"
    if bad == "initial":
        formula["initializers"]["y"] = "base"
    if bad == "feedback":
        spec["graph"]["sources"]["y"].append("d")
    if bad == "nonlinear":
        formula["equations"]["d"] = "abs(base)+y+b"
    assert search.intercept(spec, "d") is None


def test_profile_agrees_with_reintegration_and_attains_lower_bound():
    e, item = _case()
    obj = search.ResponseObjective(e, item)
    x = e.start.copy()
    values = e.model.run(e.records, x)
    assert not e._admissible(values)
    obj.project(values, x)
    again = e.model.run(e.records, x)
    assert e._admissible(again)
    for (v, _), (w, _) in zip(values, again, strict=True):
        np.testing.assert_allclose(v, w)
    assert min(v[0].min() for v, _ in again) == pytest.approx(
        1 + search.MARGIN_SD * e.scale[0]
    )
    assert x[e.keys.index("gain")] == 3


def test_matching_objective_and_failure():
    e, item = _case()
    obj = search.ResponseObjective(e, item)
    err = np.zeros_like(e.obs)
    err[obj.channel, 3:] = np.array([10, 1, 2]) / e.scales["y"]
    delta = obj.residual(err, True)[err.size :]
    # Before onset, the error is excluded from the pair. Afterwards it equals truth.
    assert delta @ delta == pytest.approx(search.PAIR_WEIGHT * err.size)
    with pytest.raises(ValueError, match="Mismatched"):
        search.ResponseObjective(e, item | {"pairs": []})
    with pytest.raises(ValueError, match="Invalid"):
        search.search(obj, "unknown", 20)


def test_matched_allowances_and_recovery():
    e, item = _case()
    obj = search.ResponseObjective(e, item)
    for policy in search.POLICIES:
        searches = search.search(obj, policy, 60)
        assert len(searches) == 2
        for shots in searches:
            assert sum(s["calls"] for s in shots) <= 60
            if policy != "pooled":
                assert shots[-1]["parameters"] is not None
                assert e.replay(shots[-1]) is not None


def test_calibration_cannot_change_formula_or_split():
    e, item = _case()
    item = item | {"parent_id": "p", "spec": e.spec}
    panel = {"task": "task", "fit_ids": ["train_0"], "fit_data_sha256": "abc"}
    warm = deepcopy(panel | item | {"contract": {}})
    warm["spec"]["formula"]["parameters"]["gain"] = 8
    runner._match(item, warm, panel, {})
    with pytest.raises(ValueError, match="matched sibling"):
        runner._match(item, warm | {"fit_ids": ["train_1"]}, panel, {})
    warm["spec"]["formula"]["equations"]["y"] = "8*gain*u"
    with pytest.raises(ValueError, match="matched sibling"):
        runner._match(item, warm, panel, {})


def test_control_reuses_proof_without_a_fictitious_pair():
    from scripts.check_revision_disposal import OffsetControl

    e, _ = _case()
    with pytest.raises(ValueError, match="unrevised"):
        OffsetControl(e)
    del e.spec["revision"]
    control = OffsetControl(e)
    assert len(control.adjust) == 1
    assert not control.pairs
    with pytest.raises(ValueError, match="comparator"):
        control.residual(e.obs, True)
    searches = search.search(control, "constrained", 40)
    assert all(engine[-1]["parameters"] is not None for engine in searches)
