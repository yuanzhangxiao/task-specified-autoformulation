"""Synthetic comparisons using only training events, with no model name or labels."""

import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.function_arguments import numerical, rank
from scripts.shape_arguments import screen


def _drivers():
    rng = np.random.default_rng(1153)
    g = np.repeat(np.arange(8), 72)
    x, y = rng.uniform(-1, 1, (2, len(g)))
    n = np.column_stack((np.ones(len(g)), x, y, x))
    return x, y, n, g


def _loss(value, target, n, g):
    """Explicit cross-event least squares, independent of the deletion update."""
    a = n if value is None else np.column_stack((n, value))
    loss = 0
    for i in np.unique(g):
        fit = g != i
        b = np.linalg.lstsq(a[fit], target[fit], rcond=None)[0]
        loss += np.sum((target[~fit] - a[~fit] @ b) ** 2)
    return loss


@pytest.mark.parametrize(
    "op,template,law,fixed",
    [
        ("tanh", "A*X", lambda x, y: np.tanh(3 * x), 0.645873),
        ("sigmoid()", screen.SUM, lambda x, y: expit(3 * x - 3 * y), 1),
        ("sin(T)", screen.PRODUCT, lambda x, y: np.sin(1.5 * x * y), 1),
        (
            "sin(T)",
            screen.INTERACTION,
            lambda x, y: np.sin(3 * x - 1.5 * y + 3 * x * y),
            0.332275,
        ),
        (
            "tanh",
            screen.RATIOS[0],
            lambda x, y: np.tanh(1.5 * x / (1 + 9 * y * y)),
            0.644721,
        ),
        (
            "asinh(T)",
            screen.RATIOS[1],
            lambda x, y: np.arcsinh(3 * y / (1 + 25 * x * x)),
            0.576237,
        ),
        (
            "T/(1+abs(T))",
            "A*X**2+B*Y**2",
            lambda x, y: (1.5 * x * x - 3 * y * y) / (1 + abs(1.5 * x * x - 3 * y * y)),
            0.004118,
        ),
        (
            "log(1+C*T^2)",
            screen.SUM,
            lambda x, y: np.log1p(2 * (1.5 * x - 3 * y) ** 2),
            1,
        ),
        ("exp(-T**2)", "A*Y", lambda x, y: np.exp(-2.25 * y * y), 0.821740),
    ],
)
def test_fixed_sum_product_vs_ranking(op, template, law, fixed):
    x, y, n, g = _drivers()
    target = 3.5 - 1.6 * x + 0.4 * y - 2.5 * law(x, y)
    result = rank([op], x, y, target, n, g)
    leader = result["ranked"][0]
    assert leader["term"]["template"] == template
    assert leader["events_improved"] == 8
    assert leader["score"] == pytest.approx(1, abs=1e-12)
    assert result["diagnostics"][0]["best_fixed_score"] == pytest.approx(
        fixed, abs=1e-6
    )
    # Do not give any hidden setting to the selector. Check the returned replay.
    p = numerical(leader["term"], x, y)
    assert _loss(p, target, n, g) < 1e-22
    assert result == json.loads(json.dumps(result, allow_nan=False))


def test_reordering_units_and_renaming_events_after_normalization():
    x, y, n, g = _drivers()
    r = np.sin(3 * x + 1.5 * y - 3 * x * y) + np.sin(5 * y) * 0.12
    ops = ["tanh", "sin", "cos"]
    args = ops, x, y, r, n, g
    first = rank(*args)
    assert first == rank(*args)
    assert len(first["ranked"]) == 3
    # Neither event names nor ordering may become a predictive signal.
    idx = np.random.default_rng(5).permutation(len(g))
    names = np.array([f"schedule-{7 - i}" for i in g])
    xm, ym = 1000 * x + 4, y / 40 - 8
    other = rank(
        ops,
        (xm[idx] - 4) / 1000,
        (ym[idx] + 8) * 40,
        (-1.6 * r + 2 - 0.9 * x)[idx],
        n[idx, ::-1] * [1e-9, 3, 2, 1e8],
        names[idx],
    )
    assert [z["term"] for z in first["ranked"]] == [z["term"] for z in other["ranked"]]
    for a, b in zip(first["ranked"], other["ranked"], strict=True):
        effect = numerical(a["term"], x, y)
        expected = 1 - _loss(effect, r, n, g) / _loss(None, r, n, g)
        assert a["score"] == pytest.approx(expected, abs=2e-12)
        assert b["score"] == pytest.approx(expected, abs=2e-12)


def test_candidate_propagation_to_observations_and_per_event_qr():
    rng = np.random.default_rng(127)
    g = np.repeat(np.arange(8), 101)
    x, y = rng.uniform(-1, 1, (2, 31))
    n = rng.normal(size=(len(g), 7))
    p = rng.normal(size=(len(g), len(x)))
    r = -2.3 * p @ (expit(3 * x * y) - 0.5) + n[:, 1] + 0.01 * rng.normal(size=len(g))
    ops = ["sigmoid", "tanh", "sin"]
    a = rank(ops, x, y, r, n, g, projection=p)
    # Retain the part of the correction orthogonal to all tangent directions.
    full = np.column_stack((r, n, p))
    blocks = [np.linalg.qr(full[g == i], mode="r") for i in np.unique(g)]
    group = np.repeat(np.arange(len(blocks)), [len(z) for z in blocks])
    rr = np.vstack(blocks)
    b = rank(ops, x, y, rr[:, 0], rr[:, 1:8], group, projection=rr[:, 8:])
    assert a["ranked"][0]["term"]["template"] == screen.PRODUCT
    assert a["ranked"][0]["score"] > 0.999
    for first, second in zip(a["ranked"], b["ranked"], strict=True):
        assert first["term"] == second["term"]
        v = p @ numerical(first["term"], x, y)
        expected = 1 - _loss(v, r, n, g) / _loss(None, r, n, g)
        for row in (first, second):
            assert row["score"] == pytest.approx(expected, abs=2e-12)
    assert not rank(ops, x, y, r, n, g, projection=0 * p)["ranked"]


def test_event_specific_response_is_not_confirmed_by_more_knots():
    x = np.tile(np.linspace(-1, 1, 50), 6)
    g = np.repeat(np.arange(6), 50)
    n = np.empty((len(g), 0))
    only_once = np.where(g == 0, x, 0)
    assert rank(["sin"], x, x, np.sin(x) * (g == 0), n, g)["ranked"] == []
    one = rank(["sin"], only_once, only_once, np.sin(only_once), n, g)
    assert not one["ranked"] and one["diagnostics"][0]["unidentified"] > 0
    shared = rank(["sin"], x, x, np.sin(3 * x), n, g)
    assert shared["ranked"][0]["score"] == pytest.approx(1)
    assert all("Y" not in c["term"]["template"] for c in shared["ranked"])


def test_untrusted_proposal_and_duplicate_diagnostics_and_replay():
    x, y, n, g = _drivers()
    r = expit(3 * x * y) - 0.5
    ops = [
        "sqrt(T)",
        None,
        ["x"],
        "T.__class__",
        "T-T",
        "sigmoid",
        "sigmoid()",
        "sigmoid(T)",
        "2*sigmoid(T)-1",
    ]
    out = rank(ops, x, y, r, n, g, limit=2)
    assert len(out["ranked"]) == 2
    s = out["diagnostics"]
    assert [t["status"] for t in s] == [
        "no_safe_setting",
        "invalid_operation",
        "invalid_operation",
        "invalid_operation",
        "redundant",
        "scored",
        "duplicate_operation",
        "duplicate_operation",
        "scored",
    ]
    assert s[-1]["equivalent"] >= 1
    assert out["ranked"][0]["term"]["template"] == screen.PRODUCT
    assert rank(ops, x, y, r, n, g, limit=1)["ranked"] == out["ranked"][:1]
    assert rank(ops, x, y, x, n, g)["status"] == "no_residual_after_refit"
    assert rank([], x, y, r, n, g)["ranked"] == []


def test_fail_closed_on_bad_evidence():
    x, y, n, g = _drivers()
    args = [["sigmoid"], x, y, y, n, g]
    for k, bad in [
        (0, "sigmoid"),
        (1, x * 1.5),
        (1, x[:, None]),
        (2, y[:-1]),
        (3, y[:-2]),
        (3, np.full(len(y), np.nan)),
        (3, np.empty((len(y), 0))),
        (4, x),
        (4, n[:-1]),
        (5, g[:-1]),
        (5, np.full(len(g), np.inf)),
    ]:
        edit = args.copy()
        edit[k] = bad
        with pytest.raises(ValueError):
            rank(*edit)
    for controls in [
        {"projection": n},
        {"projection": np.ones((len(g), 1))},
        {"limit": True},
        {"limit": -1},
        {"limit": 1.5},
    ]:
        with pytest.raises(ValueError):
            rank(*args, **controls)


def test_operation_with_own_coefficient_and_repeated_driver():
    x, _, n, g = _drivers()
    r = np.log1p(2 * (3 * x) ** 2) + n[:, 2]
    picked = rank(["log(1+C*T**2)"], x, x, r, n, g)["ranked"][0]
    assert picked["term"] == {
        "operation": "log(1+C*T**2)",
        "template": "A*X",
        "settings": [3.0, 2.0],
    }
    np.testing.assert_allclose(numerical(picked["term"], x, x), r - n[:, 2], atol=1e-12)


def test_no_slots_for_arithmetic_cancellation_or_subnormal_gains():
    x, y, n, g = _drivers()
    r = np.sin(3 * x * y)
    choices = rank(["1e-155*T", "cos(T)**2+sin(T)**2", "sin(T)"], x, y, r, n, g)
    assert all(v["status"] == "redundant" for v in choices["diagnostics"][:2])
    assert choices["ranked"][0]["term"]["operation"] == "sin(T)"
    json.dumps(choices, allow_nan=False)


def test_supplied_composition_can_win_without_supplying_its_arguments():
    x, y, n, g = _drivers()
    a = 3 * x - 1.5 * y
    r = 6 - 2 * x + np.exp(-a * a) * np.cos(a) - 1
    bank = ["T", "sin", "tanh", "asinh", "T/(1+abs(T))", "T**2/(1+T**2)"]
    suggestion = "exp(-T**2)*cos(T)"
    control = rank(bank, x, y, r, n, g, limit=1)["ranked"][0]
    expanded = rank([*bank, suggestion], x, y, r, n, g, limit=1)["ranked"][0]
    assert control["score"] < 0.99
    assert expanded["score"] == pytest.approx(1)
    assert expanded["term"] == {
        "operation": suggestion,
        "template": screen.SUM,
        "settings": [3, -1.5],
    }
