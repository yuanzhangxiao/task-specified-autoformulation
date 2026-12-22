"""A permutation may change SLSQP rounding, but cannot change the data or gates."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import orion_feature_order as audit
from tests.test_orion_feature_fit import _focus, _report, _row


def _fixture(names):
    t = np.linspace(0, 1, 41)
    rows = [
        _row(
            f"train_{i:03d}",
            t,
            **{names[0]: (1 + i * 0.1) * t, names[1]: (1 + i * 0.3) * t},
        )
        | {"inputs": {"drive": (i * t).tolist()}, "auxiliaries": {}, "covariates": {}}
        for i in (0, 1)
    ]
    origin = np.vstack((np.c_[0.6 * t, t], np.c_[0.7 * t, 1.3 * t]))
    jac = np.zeros((len(origin), 2, 2))
    jac[: len(t), 0, 0] = 0.4 * t
    jac[len(t) :, 0, 1] = 0.4 * t

    def evaluate(z):
        return (origin if z is None else origin + jac @ z), jac

    reports = [_report(rows, origin)]
    keys = audit._keys(rows, names, reports)
    return rows, evaluate, reports, keys


def test_numeric_coordinates_ignore_renaming_and_preserve_contrasts():
    traces = []
    orders = []
    for names in (["left", "right"], ["west", "east"]):
        rows, callback, refs, keys = _fixture(names)
        original = deepcopy(refs)
        orders.append(keys)
        ordered = audit._reorder(refs, keys)
        result = audit._trace(rows, names, callback, _focus("end"), ordered)
        assert result["result"]["diagnostics"]["responses"] == 2
        assert result["result"]["checkpoints"]
        assert refs == original
        traces.append(result)
    assert orders[0][0] == orders[1][0][::-1]
    assert traces[0] == traces[1]
    assert audit._compare(*traces)["first_different_call"] is None
    permuted = audit._reorder(refs, keys, orders[0])
    assert audit._keys(rows, names, permuted) == orders[0]
    assert permuted[0]["contrasts"]["pairs"] == refs[0]["contrasts"]["pairs"][::-1]


def test_inconsistent_protections_are_not_a_permutation():
    names = ["north", "south"]
    rows, _, refs, keys = _fixture(names)
    changed = deepcopy(refs)
    changed[0]["contrasts"]["pairs"][0]["observed"] += 1e-8
    with pytest.raises(ValueError, match="Different numerical"):
        audit._reorder(refs, keys, audit._keys(rows, names, changed))
    with pytest.raises(ValueError, match="Ambiguous"):
        audit._keys(rows, ["north", "north"], refs)


def test_numeric_sort_keeps_duplicate_pairs_and_each_anchor():
    names = ["z", "a"]
    rows, _, refs, _ = _fixture(names)
    first = refs[0]
    second = deepcopy(first)
    pairs = second["contrasts"]["pairs"]
    pairs.append(pairs[0] | {"mandatory": False, "predicted": -0.5})
    refs = [first, second]
    keys = audit._keys(rows, names, refs)
    ordered = audit._reorder(refs, keys)
    assert ordered[0]["contrasts"]["pairs"] == pairs[1::-1]
    assert ordered[1]["contrasts"]["pairs"] == [pairs[1], pairs[0], pairs[2]]
    with pytest.raises(ValueError, match="Different numerical"):
        audit._reorder(refs, keys, keys[::-1])


def test_callback_difference_including_early_termination():
    x = {
        "path": [None, [0.25], [0.5]],
        "result": {"checkpoints": [[0.25]]},
        "values": "a",
    }
    y = x | {"path": x["path"][:2], "values": "b"}
    delta = audit._compare(x, y)
    assert delta["first_different_call"] == 3
    assert delta["first_max_abs_dz"] is None and delta["same_checkpoints"]
    delta = audit._compare(x, y | {"path": [None, [0.5]]})
    assert delta["first_different_call"] == 2 and delta["first_max_abs_dz"] == 0.25
