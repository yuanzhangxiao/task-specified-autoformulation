"""Check samples at t=0, loss sign, control order and rejection of partial rows."""

import pytest

from scripts.formal_ablations import tables


def test_curve_export_keeps_unscored_start_and_rejects_ragged_rows():
    row = {
        "id": "e",
        "time": 0,
        "observed": {"x": 1},
        "forecasts": {"a": {"x": 2}, "b": {"x": 3}},
    }
    case = {
        "units": {"x": "m"},
        "targets": ["x"],
        "train": {"events": [row]},
        "val": {"events": []},
    }
    data = {
        "series": [[0, 3], [1, 2], [1, 0], [2, 4]],
        "cases": {"v": case},
        "order": ["b", "a"],
    }
    x, y = tables.samples(data)
    assert not x["scored"] and y["scored"] and x["b"] == 2
    assert y["observed"] == 2 and y["a"] == 0
    data["series"][-1].pop()
    with pytest.raises(ValueError):
        list(tables.samples(data))
    with pytest.raises(ValueError):
        tables.tables(data)


def test_blank_effort_is_distinct_from_an_unused_slot():
    term = {"operation": "log(T)"}
    site = {
        "round": 1,
        "name": "A",
        "requested": True,
        "physical": "hash",
        "status": "valid",
        "reason": "stop",
        "active": 1,
        "novel": 1,
        "diagnostics": [],
        "choices": {
            "bank": {"terms": [term], "fits": {}},
            "20b": {
                "terms": [None],
                "fits": {
                    "slot1": {
                        "tag": "slot1",
                        "term": None,
                        "calls": 0,
                        "admitted": [],
                        "retained": False,
                    },
                },
            },
        },
    }
    data = {"analysis": {"expansions": {"sites": {"s": site}}}}
    a, b = tables.proposals(data)
    assert a["calls"] is None and b["calls"] == 0
    site["choices"]["20b"]["terms"] = [term]
    with pytest.raises(ValueError):
        list(tables.proposals(data))


def test_shifted_turn_has_pair_but_fails_at_measured_times():
    event = {"id": "m", "observed": {"x": 0}, "forecasts": {"f": {"x": 1}}}
    mark = {
        "trajectory_id": "m",
        "target": "x",
        "observed_pair": {"indices": [0, 1, 2], "times": [0, 1, 2]},
        "predicted_pair": {"times": [1, 2, 3]},
        "reversal_retained": False,
    }
    part = {"events": [event], "landmarks": {"f": [mark]}}
    case = {"units": {"x": "m"}, "train": part, "val": part}
    samples = {
        "cases": {"k": case},
        "series": [[4, 1, 4, 1], [1, 4, 1, 4]],
        "order": ["f"],
    }
    row = next(tables.turning_points(samples))
    assert row["has_double_peak"] and not row["ordering_retained"]
    mark["reversal_retained"] = True
    with pytest.raises(ValueError):
        next(tables.turning_points(samples))


def test_weighted_contributions_include_aliases_once_per_panel():
    def record(group, change):
        return {"panel": group, "delta": change, "left": 1, "right": 1 + change}

    tasks = {"x": record("a", 0.3), "y": record("a", 0.3), "z": record("b", 0.0)}
    item = {"pairs": {"q": {"tasks": tasks, "left": "m", "right": "n"}}}
    rows = list(
        tables.panels({"analysis": {"train": item, "val": item}, "contrasts": ["q"]})
    )
    assert rows[0]["presentation_weighted_contribution"] == pytest.approx(0.2)
    assert rows[0]["panel_weighted_contribution"] == pytest.approx(0.15)
    assert rows[0]["panel_mean_delta_without_this_panel"] == 0
