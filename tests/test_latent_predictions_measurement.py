"""Check decisions and feature definitions independently of the application."""

import numpy as np
import pytest

from scripts.latent_predictions import measurement as m


def events(cue="launch"):
    return [
        {
            "time": [2.0, 3.0, 4.0, 9.0, 11.0],
            "inputs": {cue: [6, 9, 6, 6, 6], "off": [3] * 5},
        },
        {
            "time": [0.0, 3.0, 6.0, 11.0, 12.0],
            "inputs": {cue: [2, 0, 2, 2, 2], "off": [2] * 5},
        },
    ]


def test_signed_area_nonuniform_time_and_unit_invariance():
    x = m.excursion([1.0, 3.0, 5.0], [10, 13, 7])
    assert x["largest_area"] == pytest.approx(6)
    assert x["broadest"] == pytest.approx(2.0)
    assert x["time"] == pytest.approx(3.0)
    for cue in ("launch", "feed", "Z"):
        e = events(cue)
        for factor in (0.2, 1.0, 30.0):
            for row in e:
                row["time"] = (factor * np.asarray(row["time"])).tolist()
            menu = m.Menu(e, factor, [cue, "off"])
            for method, expected in (
                ("largest_peak", 0),
                ("largest_area", 1),
                ("briefest", 0),
                ("broadest", 1),
            ):
                test = m.Test(cue, method, "early", "mean")
                window, why = menu.entries[test]
                assert not why and window.event_index == expected
                values = 7 + np.asarray(e[expected]["time"]) / factor
                observed = menu.value(window, values)
                assert observed == pytest.approx(10.5)
            e = events(cue)
    with pytest.raises(ValueError):
        m.excursion([2, 2], [3, 4])


def test_missing_cue_and_horizon_are_not_substituted():
    menu = m.Menu(events(), 1.1, ["launch", "off"])
    assert menu.entries[m.Test("off", "broadest", "tail", "mean")] == (
        None,
        "constant_input",
    )
    t = m.Test("launch", "briefest", "tail", "maximum")
    assert menu.entries[t] == (None, "short_followup")
    # The other event can support this interval, but it cannot replace this one.
    assert menu.entries[m.Test("launch", "broadest", "tail", "maximum")][0]
    assert m.result(menu, t, {})["issue"] == "short_followup"
    with pytest.raises(ValueError):
        m.Menu([events()[0] | {"targets": {"q": [1.0]}}], 1.0, ["launch"])
    with pytest.raises(ValueError):
        m.Test("launch", "briefest", "eventual", "maximum")
    with pytest.raises(ValueError):
        menu.value(m.Window(0, 0, 8, "mean"), [0] * 5)


def test_single_measurement_on_complete_interpolated_window():
    menu = m.Menu(events(), 1, ["launch"])
    values = [1, 1, 3, -2, 0]
    # Linear interpolation hits 2 at each end with a peak of 3.
    assert menu.value(m.Window(0, 3.5, 5, "mean"), values) == pytest.approx(2.5)
    assert menu.value(m.Window(0, 3.5, 5, "maximum"), values) == 3
    assert menu.value(m.Window(0, 3.5, 5, "minimum"), values) == 2


def test_largest_separation_ignores_noisy_duplicates_and_never_uses_measurements():
    menu = m.Menu(events(), 1, ["launch", "off"])
    a = {"curves": [{"p": [1] * 5}] * 2, "warnings": [], "gap": 0.0}
    b = a | {"curves": [{"p": [1] * 5}, {"p": [1, 1, 5, 3, 1]}]}
    tests = m.field(menu, "p", 2.0, a, b)
    assert len(menu.index) == 24 and len(menu.entries) == 96
    choice = m.pick(menu, tests, menu.entries)
    win = menu.entries[choice][0]
    assert tests[win]["gap"] == 2 and tests[win]["actual"] == "rival"
    assert m.pick(menu, tests, []) is None
    assert m.pick(menu, m.field(menu, "p", 2.0, a, a), menu.entries) is None
    assert (
        m.pick(
            menu, m.field(menu, "p", 2.0, a, b | {"warnings": ["bad"]}), menu.entries
        )
        is None
    )
    with pytest.raises(ValueError):
        m.pick(menu, tests, [m.Test("unknown", "briefest", "early", "maximum")])
    with pytest.raises(ValueError):
        m.direction(2, 1, -1)


def test_disjoint_predictions_need_not_hit_observation():
    r = {"issue": None, "single": 1.0, "rival": 2.0, "guard": 1e-8, "gap": 0.5}
    assert m.assess(r, 1.05, 2.0)["status"] == "single"
    assert m.assess(r, 1.95, 2.0)["status"] == "rival"
    off = m.assess(r, 3.0, 2.0)
    assert off["status"] == "neither" and off["disjoint"] and off["nearest"] == "rival"
    for tol in (0, 0.01, 0.05, 0.1, 1.0):
        assert m.agreement(tol, tol, tol) == "both"
    with pytest.raises(ValueError):
        m.assess(r | {"issue": "failed"}, 2.0, 5.0)
    assert all(v["actual"] == "same" for v in m.controls("rescaled", -1))
    assert all(v["actual"] == "rival" for v in m.controls("saturating", -1))
    assert {v["actual"] for v in m.controls("serial", 1)} == {"single", "rival"}
