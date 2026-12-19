"""Independent geometry and deterioration checks for joint refit pruning."""

import numpy as np
import pytest

from scripts.history_certificate import affine, bound, prepare
from scripts.specification_contrast import whiten


def _spec():
    return {
        "graph": {
            "variable_types": {"z": "differential", "y": "algebraic"},
            "initializers": {"z": {"mode": "map", "public_initials": ["u"]}},
            "sources": {"z": ["z", "u"], "y": ["z"]},
        },
        "formula": {
            "equations": {"z": "-exp(rate)*z+a*u", "y": "b*z"},
            "initializers": {"z": "k*u"},
            "parameters": {"rate": 0.0, "a": 0.0, "b": 1.0, "k": 1.0},
        },
    }


def _row(index, u, y):
    return {
        "trajectory_id": f"train_{index}",
        "time": list(range(len(u))),
        "inputs": {"u": u},
        "covariates": {},
        "auxiliaries": {},
        "targets": {"y": y},
    }


def test_linear_scope_restricts_products_and_nonlinearities():
    for expression in ("k*x+exp(a)*z", "x/abs(k)", "a**2", "2*(k*x-z)"):
        assert affine(expression, {"k", "a"})
    for expression in ("x*z", "x/y", "sin(x)", "x**2", "exp(a*x)"):
        assert not affine(expression, {"k", "a"})


def test_affine_superposition_without_any_identical_histories():
    rows = [_row(i, [i, i, i], [i, i**2, i**2]) for i in range(3)]
    # Orthogonal to (1,1,1) and (0,1,2) is (1,-2,1).
    # Squared residual = 4/6 at each post-initial time, scale 2.
    p = prepare(_spec(), rows, {"y": 2.0})
    assert p.bound() == pytest.approx(
        {"identical": 0.0, "span": 1 / 18, "lower": 1 / 18}
    )
    assert p.bound(sd=0.5, length=0)["lower"] == pytest.approx(4 / 3)
    for name, expr in [("z", "-exp(rate)*z+a*u*u"), ("y", "b*z**2")]:
        s = _spec()
        s["formula"]["equations"][name] = expr
        assert bound(s, rows, {"y": 1})["lower"] == 0
    s = _spec()
    s["formula"]["initializers"]["z"] = "k*u*u"
    assert bound(s, rows, {"y": 1})["lower"] == 0


def test_identical_prefixes_split_but_never_merge_again():
    rows = [_row(i, [0, 0, i, 0], [7, 2 * i, i * i, i * i]) for i in range(2)]
    s = _spec()
    s["formula"]["equations"]["y"] = "b*z**2"
    v = bound(s, rows, {"y": 1})
    assert v["span"] == 0
    assert v["lower"] == v["identical"] == pytest.approx(1 / 3)
    # Jointly refitting may reactivate a syntactic edge even if a starts at zero.
    assert bound(_spec(), rows, {"y": 1})["lower"] == pytest.approx(1 / 3)
    # The second sample onward can absorb any transformed residual.
    assert bound(s, rows, {"y": 1}, sd=0.5, length=0.3)["lower"] == pytest.approx(8.0)
    rows[0]["inputs"]["u"][0] = 1
    assert bound(s, rows, {"y": 1})["lower"] == 0


def test_whitened_sse_matches_directly_projected_whitened_observations():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    times = [0.0, 0.2, 0.8, 2.0, 4.0]
    y = np.column_stack([x, x * x, 2 * x - 3, x**3, 1 + x])
    rows = [
        _row(i, [x[i]] * len(times), v.tolist()) | {"time": times}
        for i, v in enumerate(y)
    ]
    # An unconstrained affine least-squares fit per time after whitening.
    w = whiten(times[1:], y[:, 1:].T / 3.0, 0.15, 0.3 * times[-1]).T
    z = np.column_stack([np.ones_like(x), x])
    opt = np.linalg.lstsq(z, w, rcond=None)[0]
    sse = np.sum((z @ opt - w) ** 2)
    val = bound(_spec(), rows, {"y": 3}, sd=0.15, length=0.3)
    assert 0 < val["lower"] <= sse
    assert val["lower"] == pytest.approx(sse)


def test_tiny_input_direction_survives_and_grid_groups_are_weighted_by_event():
    rows = [_row(i, [i * 1e-30] * 2, [0, i]) for i in range(3)]
    assert bound(_spec(), rows, {"y": 1})["lower"] == 0
    rows.extend([_row(3, [0] * 3, [0, 0, 0]), _row(4, [0] * 3, [0, 2, 2])])
    assert bound(_spec(), rows, {"y": 1})["lower"] == pytest.approx(2 / 5)


def test_untrusted_sources_splits_laws_and_hidden_maps_fail_closed():
    rows = [_row(i, [0, 1], [0, i]) for i in range(2)]
    for kw in (
        {"sd": 1},
        {"length": 1},
        {"sd": 0, "length": 0},
        {"sd": 1, "length": -1},
    ):
        with pytest.raises(ValueError):
            bound(_spec(), rows, {"y": 1}, **kw)
    s = _spec()
    s["graph"]["sources"]["z"].remove("u")
    with pytest.raises(ValueError, match="needs"):
        bound(s, rows, {"y": 1})
    for change in [{"scope": "trajectory"}, {"mode": "unknown"}]:
        s = _spec()
        s["graph"]["initializers"]["z"].update(change)
        with pytest.raises(ValueError, match="Unsupported initializer"):
            bound(s, rows, {"y": 1})
    rows[0]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="unique train"):
        bound(_spec(), rows, {"y": 1})
