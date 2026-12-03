"""Fit-only sparse search, coordinate shifts, equivalent bases and causal rollout."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest

from autoformalism.research.public_signal_equations import forecast, refit, search


def _rows():
    rows = []
    for i in range(5):
        rng = np.random.default_rng(i)
        time = np.r_[0, np.cumsum(rng.uniform(0.06, 0.11, 70))]
        a = rng.normal(size=len(time))
        b = rng.normal(size=len(time))
        h = np.diff(time)
        # Direct integral, independent of the constructor and its rollout.
        y = 0.8 + np.r_[0, np.cumsum(2.4 * h * (b[1:] + b[:-1]) / 2 - 1.7 * np.diff(a))]
        rows.append(
            {
                "id": f"train_{i:03d}",
                "time": time,
                "targets": {"q": y},
                "supplied": {"x": a, "w": b},
            }
        )
    return rows


def test_search_from_names_and_units_discovers_new_coordinate():
    rows = _rows()
    units = {"x": "u", "w": "u", "q": "v"}
    fits = [
        search(
            rows[:3],
            "q",
            units,
            allow_increments=flag,
            max_terms=2,
            finalists=3,
            max_nfev=5,
        )
        for flag in (False, True)
    ]
    assert fits[0]["models"][0]["train_nmse"] > 1e-3
    winner = fits[1]["models"][0]
    assert {(r["kind"], tuple(r["channels"])) for r in winner["terms"]} == {
        ("level", ("w",)),
        ("increment", ("x",)),
    }
    assert winner["train_nmse"] < 1e-20
    for row in rows[3:]:
        pred = forecast(winner, row["time"], row["targets"]["q"][0], row["supplied"])
        np.testing.assert_allclose(pred, row["targets"]["q"], atol=1e-10)
    new = refit(winner, rows, max_nfev=7)
    assert new["id"] == winner["id"] and new["train_nmse"] < 1e-20


def test_contrasts_are_independently_enumerated_and_redundancies_counted():
    rows = _rows()
    units = dict.fromkeys(["x", "w", "q"], "same")
    out = search(
        rows, "q", units, allow_increments=False, max_terms=3, finalists=3, max_nfev=0
    )
    d = out["diagnostics"]
    assert d["terms_available"] == 7  # 3 levels, 3 contrasts, 1 constant
    assert d["enumerated"] == sum(
        len(list(combinations(range(7), k))) for k in (1, 2, 3)
    )
    assert d["rank_deficient"] > 0 and d["equivalent_full_rank_supports"] > 0
    assert d["enumerated"] == (
        d["unique_full_rank_spaces"]
        + d["equivalent_full_rank_supports"]
        + d["rank_deficient"]
    )
    rows[0]["id"] = "validation_000"
    with pytest.raises(ValueError, match="train_"):
        search(rows, "q", units, allow_increments=False)


def test_rollout_uses_only_current_and_past_public_signals_with_changing_grid():
    model = {
        "target": "v",
        "terms": [
            {"kind": "level", "channels": ["v"], "coefficient": -2.0},
            {"kind": "increment", "channels": ["a"], "coefficient": 1.5},
        ],
    }
    t = np.array([0.0, 0.22, 0.41, 0.6, 0.87, 1.0])
    supplied = {"a": 1 + 2 * t}
    expected = 1.5 + (5 - 1.5) * np.exp(-2 * t)
    np.testing.assert_allclose(forecast(model, t, 5, supplied), expected, atol=1e-12)
    changed = deepcopy(supplied)
    changed["a"][4:] = 123
    np.testing.assert_array_equal(
        forecast(model, t, 5, changed)[:4],
        forecast(model, t[:4], 5, {"a": supplied["a"][:4]}),
    )
    with pytest.raises(ValueError, match="exogenous"):
        forecast(model, t, 5, {**supplied, "v": expected})


def test_target_can_evolve_without_supplied_channels():
    t = np.arange(12.0)
    rows = [{"id": "train_0", "time": t, "targets": {"x": 7 + t}, "supplied": {}}]
    m = search(rows, "x", {"x": "m"}, allow_increments=True, max_terms=1)["models"][0]
    np.testing.assert_allclose(forecast(m, t, 7.0, {}), 7 + t)
