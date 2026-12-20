"""An independent balance with a different driver count and schedule."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research.integrated_forecast import inputs
from scripts.automatic_graphs import balance, contract
from tests.test_automatic_graphs_contract import public

pytest.importorskip("casadi")


def data():
    text, _ = public()
    rows = []
    for i in range(6):
        t = np.linspace(0.0, 2.0, 71)
        u = 0.3 + np.sin(t * (i + 1)) + 0.25 * i

        def law(s, r, u=u, t=t):
            y, w, z = r
            # No nonlinear activation. Three different characteristic times.
            return [
                np.interp(s, t, u) + w + z - 1.7 * y,
                0.5 * np.interp(s, t, u) - 2.3 * w,
                5 * (0.6 * y - z),
            ]

        y = solve_ivp(
            law, (0.0, 2.0), [i * 0.12, 1.0, 0.0], t_eval=t, rtol=1e-9, atol=1e-10
        ).y[0]
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "inputs": {"force": u.tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {"level": y.tolist()},
            }
        )
    return text, rows


def test_end_to_end_from_just_one_anonymous_driver(tmp_path):
    text, rows = data()
    c = contract.read(text, rows)
    fit = balance.train(tmp_path, c, rows[:-1])
    assert fit == balance.train(tmp_path, c, rows[-2::-1])
    assert fit["selected"] is not None
    r = rows[-1]
    y = balance.predict(fit, inputs(r))["level"]
    assert y[0] == r["targets"]["level"][0]
    assert np.sqrt(np.mean((np.array(y) - r["targets"]["level"]) ** 2)) < 0.025
    with pytest.raises(ValueError):
        balance.predict(fit, r)
    with pytest.raises(ValueError):
        balance.train(tmp_path, c, rows)
    with pytest.raises(ArithmeticError, match="qualified"):
        balance.predict(fit | {"selected": None}, inputs(r))
    bad = deepcopy(fit)
    bad["roster"][fit["selected"]]["issues"] = ["empty_port"]
    with pytest.raises(ValueError, match="Unqualified"):
        balance.predict(bad, inputs(r))
