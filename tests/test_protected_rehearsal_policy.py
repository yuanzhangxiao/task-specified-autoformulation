"""Success and failure controls for the protective decision rule."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.protected_rehearsal import policy, shapes
from tests.test_coupled_revision_system import term


def test_drop_does_not_migrate_to_another_interval():
    t = np.arange(51)
    y = np.interp(t, [0, 10, 20, 35, 50], [2, 7, 3, 11, 2])
    p = np.interp(t, [0, 10, 15, 20, 35, 50], [2, 7, 3, 6.99, 11, 2])
    for sign, label in ((1, "high"), (-1, "low")):
        a = shapes.trace(t, sign * y, sign * y, 1)
        b = shapes.trace(t, sign * y, sign * p, 1)
        k = label + "_swing_first"
        assert a[k]["ok"] and not b[k]["ok"]
        assert b[k]["observed"] == b[k]["own_depth"] == 4
        assert b[k]["predicted"] == pytest.approx(0.01)

        def summary(q):
            return {"shapes": [{"row": 0, "output": 2, "tests": q}]}

        assert f"feature/0/2/{k}" in shapes.lost(summary(a), summary(b))
        assert not shapes.lost(summary(b), summary(a))
        b[k]["observed"] = 60
        with pytest.raises(ValueError):
            shapes.lost(summary(b), summary(a))


def test_clock_units_and_flat_observations():
    t = np.linspace(0, 10, 21)
    y = np.interp(t, [0, 5, 10], [2, 7, 2])
    p = np.interp(t, [0, 7, 10], [2, 7, 4])
    a = shapes.trace(t, y, p, 3)
    assert not a["high_time"]["ok"] and a["high_extreme"]["ok"]
    assert not a["end"]["ok"]
    b = shapes.trace(t * 25 + 1, 3 * y + 6, 3 * p + 6, 9)
    assert [m["ok"] for m in a.values()] == [m["ok"] for m in b.values()]
    assert shapes.trace(t, y * 0, y * 0, 1) == {}
    assert "high_time" not in shapes.trace(t, t, t, 2)
    h = np.ones_like(t) * 2
    assert not shapes.trace(t, y, h, 1)["high_time"]["ok"]
    with pytest.raises(ValueError):
        shapes.trace(t[::-1], y, p, 3)


def candidate(nmse, terms=(), kind=None):
    return {
        "review": {"report": {"nmse": nmse}},
        "model": {"terms": list(terms)},
        "route": {"kind": kind} if kind else None,
    }


def test_band_does_not_chain_and_excludes_invalid_candidates():
    x = term("tanh(T)")
    a = candidate(0.0109)
    b = candidate(0.01048, [x])
    c = candidate(0.010, [x, x])
    assert policy.simplest([a, b, c]) is b
    assert policy.simplest([a, c]) is c
    assert policy.simplest([a, b]) is a
    assert (
        policy.simplest(
            [candidate(0.01, kind="lag"), candidate(0.0104, kind="direct")]
        )["route"]["kind"]
        == "direct"
    )
    assert policy.simplest([b, candidate(0.01049, [term("T")])]) is not b
    with pytest.raises(ValueError):
        policy.simplest([a, candidate(np.nan)])
    with pytest.raises(ValueError):
        policy.cost(candidate(0.01, [term("bad(T)")]))


def _review():
    pair = {
        "driver": "x",
        "target": "d",
        "off": "a",
        "on": "b",
        "start": 1,
        "peak_time": 2.0,
        "observed": 2.0,
        "predicted": 0.7,
        "rms": 1.0,
        "error_sd": 0.5,
        "sign_ok": True,
        "informative": True,
        "mandatory": True,
        "adequate": False,
    }
    r = {
        "nmse": 0.01,
        "events": {"a": {"d": 0.01}, "b": {"d": 0.01}},
        "per_target": {"d": 0.01},
        "landmarks": [],
        "reasons": [],
        "repeated": [],
        "shapes": [],
        "contrasts": {"scope": "same", "pairs": [pair]},
    }
    return {"problems": [], "check_nmse": 0.01, "report": r}


def test_rescue_checks_both_grids_protects_previous_success():
    a = _review()
    f = a["report"]["contrasts"]["pairs"][0]
    b = deepcopy(a)
    b["report"]["contrasts"]["pairs"][0]["adequate"] = True
    b["report"]["contrasts"]["pairs"][0]["predicted"] = 1.9
    ref = [{"review": a}]
    assert policy.guard(b, ref, focus=f) == ["coarse_response"]
    b["coarse_adequate"] = True
    assert not policy.guard(b, ref, focus=f)
    assert policy.guard(b, ref) == ["no_stable_improvement"]
    b["check_nmse"] = 0.0102
    assert "rescue_loss" in policy.guard(b, ref, focus=f)
    assert any("x/d" in v for v in policy.guard(a, [{"review": b}]))
    with pytest.raises(ValueError):
        policy.guard(a, [{"review": b}], focus=f)


def test_nominates_informative_rare_miss_before_larger_error():
    r = _review()["report"]
    cols = r["contrasts"]["pairs"]
    rows = [{"trajectory_id": q, "inputs": {"x": [], "u": []}} for q in "ab"]
    cols += [cols[0] | {"driver": "u", "mandatory": False, "error_sd": 3.0}]
    assert policy.missing(r, rows, ["d"]) is cols[0]
    cols[0]["adequate"] = True
    assert policy.missing(r, rows, ["d"]) is cols[1]
    cols[1]["informative"] = False
    assert policy.missing(r, rows, ["d"]) is None
