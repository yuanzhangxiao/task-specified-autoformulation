"""Public-only construction and closed-loop forecast of scalar and coupled equations."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import freeze_candidates as fc


def test_scalar_coordinate_search_and_development_fit_boundary():
    rows = []
    for i in range(3):
        t = np.linspace(0, 4, 41)
        u = np.sin(t * (1 + i))
        y = i + 3 * (u - u[0])
        rows.append(
            {"id": f"train_{i}", "time": t, "supplied": {"u": u}, "targets": {"y": y}}
        )
    pool = fc.nominate(rows, {"u": "U", "y": "Y"}, allow_increments=True, max_terms=1)
    model = fc.fit_candidate(pool[0], rows, max_nfev=3)
    out = fc.forecast(model, rows[0]["time"], {"y": 0.0}, rows[0]["supplied"])
    np.testing.assert_allclose(out["y"], rows[0]["targets"]["y"], atol=1e-12)
    desc = fc.describe(model)
    assert desc["parameter_count"] == 1 and desc["latent_count"] == 0
    assert set(desc["equations"]) == {"y", "dq_y/dt"}
    assert desc["initial_dependencies"]["q_y"] == ["y", "u"]
    with pytest.raises(ValueError, match="training"):
        fc.fit_candidate(pool[0], [rows[0] | {"id": "val_000"}])
    with pytest.raises(ValueError, match="initial"):
        fc.forecast(model, rows[0]["time"], {"y": [0.0, 1.0]}, rows[0]["supplied"])


def _term(kind, names, coef):
    return {"kind": kind, "channels": names, "coefficient": coef}


@pytest.mark.parametrize(
    "time", [np.linspace(0, 1, 31), np.array([0, 0.02, 0.13, 0.55, 0.7, 1.0])]
)
def test_coupled_shift_and_target_driven_hidden_match_independent_integration(time):
    u = time**2
    model = {
        "fitted": True,
        "targets": ["a", "b"],
        "supplied": ["u"],
        "terms": {
            "a": [_term("level", ["b"], 1.0), _term("increment", ["u"], 0.3)],
            "b": [_term("level", ["z"], 2.0), _term("level", ["b"], -0.4)],
        },
        "memory": {
            "name": "z",
            "driver": "a",
            "receiver": "b",
            "center": 0.2,
            "tau": 0.15,
        },
    }
    expected = [[0.8, 0.5, 0.0]]
    for t0, t1, v0, v1 in zip(time[:-1], time[1:], u[:-1], u[1:], strict=True):
        rate = (v1 - v0) / (t1 - t0)

        def rhs(t, x, rate=rate):
            a, b, z = x
            return [b + 0.3 * rate, 2 * z - 0.4 * b, (a - 0.2 - z) / 0.15]

        result = solve_ivp(
            rhs, (t0, t1), expected[-1], method="DOP853", rtol=1e-12, atol=1e-14
        )
        expected.append(result.y[:, -1])
    pred = fc.forecast(model, time, {"a": 0.8, "b": 0.5}, {"u": u})
    np.testing.assert_allclose(
        np.array(expected)[:, :2], np.column_stack(list(pred.values())), atol=2e-11
    )
    graph = fc.describe(model)["dependencies"]
    assert set(graph["a"]) == {"b", "u"}
    assert set(graph["z"]) == {"a", "z"} and graph["b"] == ["b", "z"]
    model = deepcopy(model)
    model["terms"]["b"][0]["coefficient"] = 0.0
    assert "z" not in fc.describe(model)["dependencies"]["b"]


def test_memory_revision_reserves_requested_delayed_link_and_refits():
    names = {"a": "x", "b": "y", "u": "v"}
    rows = []
    for i in range(4):
        t = np.linspace(0, 4, 41)
        u = np.sin(t + i)
        a = i + np.cos(t + i)
        b = 0.6 + np.sin(t * 0.8 + i)
        rows.append(
            {
                "time": t,
                "id": f"train_{i}",
                "targets": {"a": a, "b": b},
                "supplied": {"u": u},
            }
        )
    base = fc.fit_candidate(fc.nominate(rows, names, max_terms=1)[0], rows, max_nfev=2)
    opts = fc.nominate_memory(
        base, rows, names, target="a", required_link=("a", "b"), finalists=2
    )
    assert opts[0]["memory"]["driver"] == "a" and opts[0]["memory"]["receiver"] == "b"
    fitted = fc.fit_candidate(opts[0], rows, max_nfev=2)
    assert fc.describe(fitted)["initializations"]["z"] == "z(0) = 0"
    assert "z" in fc.describe(fitted)["dependencies"]["b"]
    assert fitted["optimizer_nfev"] <= 2
    assert set(fc.forecast(fitted, t, {"a": 0.5, "b": 0.1}, {"u": u})) == {"a", "b"}
