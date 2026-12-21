"""Pair by law rather than treating seeds or time samples as independent."""

import numpy as np
import pytest

from scripts.equal_expansion import analysis, overview, prefix


def test_stratification_and_paired_difference():
    groups = ["a", "b", "a", "c", "b"]
    ids = analysis.paired_indices(groups)
    assert ids.shape == (10000, 5)
    assert np.isin(ids[:, :2], [0, 2]).all()
    assert np.isin(ids[:, 2:4], [1, 4]).all()
    assert (ids[:, -1] == 3).all()
    assert np.array_equal(ids, analysis.paired_indices(groups))
    x = np.array([1, 2, 8, 3, 2])
    y = x - np.array([1, 0, 1, 0, 0])
    s = analysis.difference(x, y, ids)
    assert s["difference"] == 0.4
    assert s["interval"] == [0.4, 0.4]
    assert s["omission_range"] == [0.25, 0.5]
    assert s["numerical"] == s["practical"] == [0, 3, 2]


def test_material_changes_and_orientation():
    x = np.array([1e-4, 1e-4, 0.9, 1.04, 1.06])
    y = np.array([1.1e-4, 3e-4, 1, 1, 1])
    assert analysis.counts(x, y, False) == [3, 0, 2]
    assert analysis.counts(x, y, True) == [2, 2, 1]
    with pytest.raises(ValueError):
        analysis.counts(x, y[:-1], False)
    with pytest.raises(ValueError):
        analysis.counts(x, -y, False)
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.analyze({"a": {"draws": {"1": 0}}}, {"calls": 4})


def test_new_history_stays_new_on_reconvergence():
    def event(a, b):
        return {"time": [0, 1, 2, 3], "inputs": {"flow": a, "temperature": b}}

    common = [0, 0, 0, 0]
    observed = [event(common, common), event(common, [0, 1, 1, 0])]
    new = [event(common, [0, 1, 0, 0]), event([0, 1, 0, 0], common)]
    assert prefix.novel(observed, new).tolist() == [
        [False, False, True, True],
        [False, True, True, True],
    ]
    with pytest.raises(ValueError, match="No novel"):
        prefix.novel(observed, observed)
    with pytest.raises(ValueError, match="times differ"):
        prefix.novel(observed, [new[0] | {"time": [0, 2, 3, 4]}])


def test_example_selects_middle_schedule_after_averaging_draws():
    def record(scores):
        return {
            "scores": {
                "a": {"fresh": np.mean(scores), "event_nmse": scores},
                "b": {"fresh": 0.0, "event_nmse": [0.0] * 3},
            }
        }

    data = {
        "case-100": {"draws": {"0": record([8, 8, 8]), "1": record([0, 0, 0])}},
        "case-101": {"draws": {"0": record([5, 5, 5]), "1": record([7, 8, 6])}},
    }
    case, row, sample, schedule = overview.example(data, "a", "b")
    assert case == "case-101" and sample == row["draws"]["1"]
    assert schedule == 0
    data["case-101"]["draws"]["1"]["scores"]["b"]["event_nmse"] = [12, 5, 4]
    assert overview.example(data, "a", "b")[3] == 2
    with pytest.raises(ValueError, match="finite"):
        overview.example({"case-1": {"draws": {"0": record([0, np.nan, 1])}}}, "a", "b")
