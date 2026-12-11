"""Family checks on actual supported equations, independent of optimizer settings."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from autoformalism.research import freeze_candidates as freeze
from autoformalism.research.pathway_family_screen import family_screen


def term(kind, *channels, coefficient=1.0):
    return {"kind": kind, "channels": list(channels), "coefficient": coefficient}


def model(terms, inputs=("u",), memory=None):
    return {
        "fitted": True,
        "targets": sorted(terms),
        "supplied": sorted(inputs),
        "terms": terms,
        "memory": memory,
    }


def event(i, t, targets, supplied):
    return {"id": f"train_{i}", "time": t, "targets": targets, "supplied": supplied}


def screen(m, rows, tol=0.01):
    return family_screen(m, rows, dict.fromkeys(m["targets"], 1.0), tol)


def memory(driver="u"):
    return {"name": "z", "driver": driver, "receiver": "y", "tau": 1.0, "center": 0.0}


def test_exact_scaled_forcing_contradiction_for_coupled_memory_and_increments():
    m = model(
        {
            "y": [term("increment", "u"), term("level", "z"), term("level", "b")],
            "b": [term("level", "y")],
        },
        memory=memory("y"),
    )
    t = [0, 1, 2]
    rows = [
        event(i, t, {"y": [0, i, end], "b": [1, 1, 1]}, {"u": [0, i, 2 * i]})
        for i, end in enumerate([3, 10, 37])
    ]
    r = screen(m, rows, tol=4.9)
    assert r["excluded"] and r["status"] == "conflict"
    (w,) = r["witnesses"]
    assert w["kind"] == "affine_superposition"
    assert (w["target"], w["time"], w["upstream_target_initials"]) == (
        "y",
        2,
        ["b", "y"],
    )
    weights = [Fraction(w["weights"][e["id"]]) for e in rows]
    assert sum(weights) == sum(a * i for i, a in enumerate(weights)) == 0
    assert w["max_error_lower_bound"] == 5
    assert not screen(m, rows, tol=5)["excluded"]
    # Every initial upstream coordinate is necessary, even with matching y(0).
    rows[1]["targets"]["b"] = [8, 8, 8]
    assert not screen(m, rows)["excluded"]


def test_internal_forcing_knot_breaks_an_apparent_superposition_relation():
    m = model({"y": [term("level", "u"), term("level", "z")]}, memory=memory("y"))
    rows = [
        event(i, [0, 1, 2], {"y": [0, i**2, i**2]}, {"u": [0, i, 2 * i]})
        for i in range(3)
    ]
    assert screen(m, rows)["excluded"]
    rows[-1]["supplied"]["u"][1] = np.nextafter(2.0, 3.0)
    assert not screen(m, rows)["excluded"]


def test_opposing_order_of_exact_driver_with_equal_initial_and_other_histories():
    m = model({"y": [term("level", "y"), term("contrast", "u", "v")]}, ("u", "v"))
    rows = [
        event(0, [0, 1, 2], {"y": [0, 0, 0]}, {"u": [0, 0, 0], "v": [0, 1, 2]}),
        event(1, [0, 1, 2], {"y": [0, 8, -4]}, {"u": [0, 1, 3], "v": [0, 1, 2]}),
    ]
    (w,) = screen(m, rows, tol=1.9)["witnesses"]
    assert w["kind"] == "opposing_driver_order"
    assert w["driver"] == "u" and w["max_error_lower_bound"] == 2
    assert not screen(m, rows, tol=2)["excluded"]
    rows[1]["supplied"]["v"][1] = 1.0001
    assert not screen(m, rows)["excluded"]


def test_held_forcing_turns_distinguish_scalar_and_one_lag_for_any_initial():
    scalar = model({"y": [term("level", "u"), term("level", "y")]})
    lag = model({"y": [term("level", "z"), term("level", "y")]}, memory=memory())
    first = event(0, [0, 1, 2, 3], {"y": [10, 14, 10, 9]}, {"u": [2] * 4})
    (w,) = screen(scalar, [first])["witnesses"]
    assert w["kind"] == "scalar_hold_turns" and w["max_error_lower_bound"] == 2
    assert not screen(lag, [first])["excluded"]
    first["targets"]["y"][-1] = 14
    (w,) = screen(lag, [first])["witnesses"]
    assert w["kind"] == "one_lag_hold_turns" and w["max_error_lower_bound"] == 2


@pytest.mark.parametrize("hidden", [False, True])
def test_real_oscillatory_feedback_solutions_do_not_imply_scalar_turn_bounds(hidden):
    if hidden:
        m = model(
            {"y": [term("level", "y"), term("level", "z", coefficient=-2)]},
            memory=memory("y"),
        )
    else:
        m = model(
            {"y": [term("level", "b")], "b": [term("level", "y", coefficient=-1)]}
        )
    rows = []
    t = np.linspace(0, 10, 101)
    for i in range(3):
        initial = dict.fromkeys(m["targets"], 1.0 + i)
        u = {"u": np.zeros_like(t)}
        ys = freeze.forecast(m, t, initial, u)
        assert np.any(np.diff(ys["y"]) < 0) and np.any(np.diff(ys["y"]) > 0)
        rows.append(event(i, t, ys, u))
    report = screen(m, rows, tol=1e-9)
    assert report["status"] == "inconclusive" and not report["excluded"]
    assert report["checks"]["y"] == ["affine_superposition"]


def test_unknown_focal_increment_prevents_false_order_proof_even_at_zero_start():
    m = model({"y": [term("level", "y", coefficient=-1), term("increment", "u")]})
    t = np.linspace(0, 4, 17)
    rows = []
    for i in (0, 1):
        u = {"u": i * np.maximum(0.0, 1 - abs(t - 1))}
        ys = freeze.forecast(m, t, {"y": 0.0}, u)
        rows.append(event(i, t, ys, u))
    assert max(ys["y"]) > 0.5 and min(ys["y"]) < -0.3
    m["terms"]["y"][1]["coefficient"] = 0.0
    report = screen(m, rows)
    assert (
        not report["excluded"] and "opposing_driver_order" not in report["checks"]["y"]
    )


@pytest.mark.parametrize("change", ["free_hidden_initial", "free_target", "nonlinear"])
def test_unrecognized_semantics_report_inconclusive(change):
    m = model({"y": [term("level", "z")]}, memory=memory())
    if change == "free_hidden_initial":
        m["memory"]["initial"] = "per_event"
    elif change == "free_target":
        m["initializers"] = {"y": "per_event"}
    else:
        m["terms"]["y"] = [term("square", "y")]
    rows = [event(0, [0, 1, 2, 3], {"y": [0, 10, 0, 10]}, {"u": [2] * 4})]
    r = screen(m, rows)
    assert r["status"] == "inconclusive" and r["unresolved"] and not r["excluded"]


def test_support_provenance_and_split_validation():
    m = model({"y": [term("constant")]})
    rows = [event(0, [0, 1, 2], {"y": [0, 10, 0]}, {"u": [2] * 3})]
    assert screen(m | {"pathway_routes": []}, rows) == screen(m, rows)
    bad = deepcopy(rows)
    bad[0]["id"] = "val_0"
    with pytest.raises(ValueError, match="training"):
        screen(m, bad)
    with pytest.raises(ValueError, match="tolerance"):
        screen(m, rows, tol=np.nan)


@pytest.mark.parametrize("hidden", [True, False])
def test_quadratic_forcing_preserves_real_hold_capacity(hidden):
    equation = [term("product", "u", "v")]
    if hidden:
        equation.append(term("level", "z"))
    m = model({"y": equation}, ("u", "v"), memory() if hidden else None)
    m["revision"] = {"target": "y"}
    row = event(0, [0, 1, 2, 3], {"y": [0, 4, 0, 4]}, {"u": [2] * 4, "v": [3] * 4})
    (w,) = screen(m, [row])["witnesses"]
    assert w["kind"] == ("one_lag_hold_turns" if hidden else "scalar_hold_turns")
    assert w["max_error_lower_bound"] == 2
    row["supplied"]["v"][2] += 0.001
    assert not screen(m, [row])["excluded"]


def test_true_quadratic_interval_cannot_be_replaced_by_endpoint_product_interpolation():
    # y'=u*v with u=i*t and v=i*(1-t), so the interior product is positive
    # even though every endpoint product vanishes and all raw inputs scale.
    m = model({"y": [term("product", "u", "v")]}, ("u", "v"))
    rows = [
        event(i, [0, 1], {"y": [0, i * i / 6]}, {"u": [0, i], "v": [i, 0]})
        for i in range(3)
    ]
    result = screen(m, rows, tol=1e-12)
    assert not result["excluded"]
    assert result["checks"]["y"] == [
        "quadratic_forcing_superposition",
        "scalar_hold_turns",
    ]
    # Four levels impose a third finite difference of zero even with u*v.
    rows.append(event(3, [0, 1], {"y": [0, 9]}, {"u": [0, 3], "v": [3, 0]}))
    (w,) = screen(m, rows)["witnesses"]
    assert w["kind"] == "quadratic_forcing_superposition"
    assert w["quadratic_forcings_checked_at_knots_and_midpoints"] == [["u", "v"]]
    assert w["max_error_lower_bound"] > 0.9


def test_square_in_one_equation_keeps_unaffected_affine_upstream_subsystem_checks():
    m = model(
        {"y": [term("level", "u")], "v": [term("square", "u"), term("level", "y")]}
    )
    rows = [
        event(i, [0, 1], {"y": [0, i * i], "v": [0, 0]}, {"u": [0, i]})
        for i in range(3)
    ]
    report = screen(m, rows)
    (w,) = report["witnesses"]
    assert (w["target"], w["kind"]) == ("y", "affine_superposition")
    assert report["checks"]["v"] == ["quadratic_forcing_superposition"]
