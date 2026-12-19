"""A gap is a warning about a pair of predictions, never proof of which is wrong."""

from copy import deepcopy
from math import fsum

import pytest

from scripts.forecast_all import inspection


def pair(x, y):
    def trial(value):
        return {
            "status": "forecast",
            "predicted": {"z": [0, value, value]},
            "warnings": [],
        }

    return {
        "method": "saved_fit",
        "attempts": {"saved_fit": trial(x), "response_reference": trial(y)},
    }


def test_bound_sharpness_and_large_common_errors():
    a = pair(5, -3)
    b = inspection.compare(a, {"z": 2})
    assert b["floor"] == 4 and b["gap"] == 16
    old = {"source": "saved_fit", "nmse": {"primary": 4, "reference": 4}}
    r = inspection.evaluate(b, a, {"z": [0, 1, 1]}, {"z": 2}, old)
    assert r["graph"] == r["reference"] == r["floor"] and r["midpoint"] == 0
    with pytest.raises(ValueError, match="identity"):
        inspection.evaluate(b | {"floor": 8}, a, {"z": [0, 1, 1]}, {"z": 2}, old)
    identical = pair(20, 20)
    same = inspection.evaluate(
        inspection.compare(identical, {"z": 2}),
        identical,
        {"z": [0, 0, 0]},
        {"z": 2},
        old | {"nmse": {"primary": 100, "reference": 100}},
    )
    assert same["floor"] == 0 and same["midpoint"] == 100


def test_usable_pair_requires_two_sources_and_a_scale():
    a = pair(2, 5)
    assert inspection.compare(a, {"z": 0})["gap"] is None
    same = a | {"method": "response_reference"}
    assert inspection.compare(same, {"z": 1})["status"] == "no_graph"
    a["attempts"]["response_reference"] = {"status": "failed"}
    assert inspection.compare(a, {"z": 1})["status"] == "no_reference"
    with pytest.raises(ValueError, match="failed"):
        inspection.compare(
            pair(0, 0)
            | {
                "method": "saved_fit",
                "attempts": pair(1, 2)["attempts"]
                | {"saved_fit": {"status": "failed"}},
            },
            {"z": 1},
        )


def test_priorities_are_permutation_invariant_and_split_cutoff_ties():
    data = [
        {
            "packet": "p",
            "gap": i,
            "graph": i,
            "reference": 0,
            "floor": i / 4,
            "midpoint": i / 4,
        }
        for i in [8, 8, 8, 1, 0, 0, 0, 0, 0]
    ] + [
        {"packet": "q", "gap": 0, "graph": 0, "reference": 0, "floor": 0, "midpoint": 0}
    ]
    reverse = deepcopy(data[::-1])
    inspection.prioritize(data)
    inspection.prioritize(reverse)
    assert data == reverse[::-1]
    assert data[0]["pooled"] == pytest.approx(1 / 3)
    assert data[2]["within"] == 0.3 and data[-1]["within"] == 0.1
    for key in ("within", "pooled"):
        assert fsum(x[key] for x in data) == pytest.approx(1)
    stats = inspection.describe(data)
    assert stats["certified_by_gap"] == 4
    assert stats["review"]["pooled"]["loss_share"] == pytest.approx(8 / 25)
    assert stats["review"]["within"]["large_error_share"] == pytest.approx(0.9 / 4)
    assert inspection.describe([]) == {"comparable": 0}
    assert inspection.describe(data[-1:])["review"]["pooled"]["loss_share"] is None
