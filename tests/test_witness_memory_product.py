"""Causal forecasting, exact interpolation, and joint constrained memory fits."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import witness_memory_product as fit
from tests.test_quiet_memory_fit import generated_case
from tests.test_witness_quadratic_fit import model


@pytest.mark.parametrize(
    "a,d", [(0, 1.0), (-0.8, 0.8), (-0.8, 0.8 + 1e-12), (0.1, 3.0)]
)
@pytest.mark.parametrize("pair", [["u", "u"], ["u", "v"]])
def test_full_original_ode_against_independent_integration(a, d, pair):
    t = np.array([0.0, 0.08, 0.29, 0.9, 1.13, 3.7])
    x = np.array(
        [[1.0, -2.0], [-1.0, 1.5], [0.0, -1.0], [4.0, 3.0], [0.0, -1.5], [1.0, 0.0]]
    )
    m = model("v")
    m["terms"][0]["coefficient"] = a
    m["decay"] = d
    term = {"inputs": pair, "centers": [0.25, 0.45]}
    m["quadratic"] = term | {"coefficient": 1.3}
    m["quadratic_memory"] = term | {"coefficient": -2.6}
    idx = [m["names"].index(n) for n in pair]
    state = np.array([4.0, m["latent_initial"]])
    targets = [state[0]]
    for i, h in enumerate(np.diff(t)):
        dx = (x[i + 1] - x[i]) / h

        def rhs(s, y, dx=dx, x0=x[i]):
            u = x0 + s * dx
            prod = (u[idx[0]] - 0.25) * (u[idx[1]] - 0.45)
            return [
                a * y[0] + 0.25 * dx[1] + y[1] + 1.3 * prod,
                -d * y[1] + m["gain"] * u[1] - 2.6 * prod,
            ]

        sol = solve_ivp(rhs, (0.0, h), state, method="DOP853", rtol=1e-12, atol=1e-13)
        assert sol.success
        state = sol.y[:, -1]
        targets.append(state[0])
    y = fit.forecast(m, t, 4.0, dict(zip(m["names"], x.T, strict=True)))
    np.testing.assert_allclose(y, targets, atol=1e-10, rtol=1e-11)


def pulse_case():
    m = model("v")
    t = np.arange(0, 6.1, 0.25)
    pulse = np.maximum(0, np.minimum(1.0, np.minimum(t, 3.0 - t)))
    rows = []
    for i, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        rows.append(
            {
                "id": f"train_{i}",
                "time": t,
                "supplied": {"u": a * pulse, "v": b * pulse},
            }
        )
    m["input_centers"] = [np.mean(np.concatenate([r["supplied"]["v"] for r in rows]))]
    pair = {"inputs": ["u", "v"], "centers": [0.0, 0.0]}
    m["quadratic"] = pair | {"coefficient": 1.5}
    m["quadratic_memory"] = pair | {"coefficient": -2.8}
    for r in rows:
        r["targets"] = {"y": fit.forecast(m, t, 2.0, r["supplied"])}
    return m, rows, pair


def test_gain_recovery_and_direct_memory_sign_reversal():
    m, rows, pair = pulse_case()
    problem = fit.prepare(m, rows, [], [], driver="v")
    ws = {"train_0": "1", "train_1": "-1", "train_2": "-1", "train_3": "1"}
    contrast = sum(int(ws[r["id"]]) * r["targets"]["y"] for r in rows)
    bounds = [
        {
            "weights": ws,
            "index": int(idx),
            "sign": s,
            "minimum_change": 0.5 * s * contrast[idx],
        }
        for s, idx in [(-1, np.argmin(contrast)), (1, np.argmax(contrast))]
    ]
    for requirements in [[], bounds]:
        out = fit.fit_cell(problem, -0.8, 0.8, pair, contrast_bounds=requirements)
        assert out["train_nmse"] < 1e-20
        assert out["contrast_audit"]["passed"]
        assert out["contrast_audit"]["applicable"] == bool(requirements)
        for field, expected in [("quadratic", 1.5), ("quadratic_memory", -2.8)]:
            assert out["model"][field]["coefficient"] == pytest.approx(
                expected, abs=1e-8
            )
    for route in ["direct", "memory"]:
        alone = fit.fit_cell(problem, -0.8, 0.8, pair, route=route)
        assert alone["train_nmse"] > 1e-3
        constrained = fit.fit_cell(
            problem, -0.8, 0.8, pair, route=route, contrast_bounds=bounds
        )
        assert constrained["status"] == "conditional_lp_infeasible"
    affine = fit.fit_cell(problem, -0.8, 0.8, contrast_bounds=bounds)
    assert affine["status"] == "conditional_lp_infeasible"
    for change in [
        {"weights": {"val_000": "1"}},
        {"index": -1},
        {"sign": 0},
        {"minimum_change": 999.0},
        {"weights": {"train_0": "0"}},
    ]:
        with pytest.raises(ValueError, match=r"[Cc]ontrast"):
            fit.fit_cell(problem, -0.8, 0.8, pair, contrast_bounds=[bounds[0] | change])


def test_fit_preserves_turns_quiet_and_signed_contrast_in_both_solver_paths(
    monkeypatch,
):
    args, quiet = generated_case()
    m, events, turns = args[:3]
    rows = [
        {
            "id": k,
            "time": e.time,
            "targets": {"y": e.target},
            "supplied": {"u": e.signals[:, 0]},
        }
        for k, e in events.items()
    ]
    prob = fit.prepare(m, rows, turns, quiet, driver="u")
    bounds = [
        {
            "weights": {"train_1": "1", "train_2": "-1"},
            "index": 4,
            "sign": 1,
            "minimum_change": 0.8
            * float(events["train_1"].target[4] - events["train_2"].target[4]),
        }
    ]
    for separated in [False, True]:
        if separated:
            original = fit.profile._phase_one

            def omit_primary(C, b, A, original=original):
                return 4 if A.shape[1] > 4 else original(C, b, A)

            monkeypatch.setattr(fit.profile, "_phase_one", omit_primary)
        result = fit.fit_cell(prob, -0.8, 0.5, ["u", "u"], contrast_bounds=bounds)
        assert all(
            result[k]["passed"] for k in ("audit", "quiet_audit", "contrast_audit")
        )
        assert result["train_nmse"] < 1e-10
        if separated:
            assert result["certificate"]["constraint_form"] == "separated_sample_pairs"


def test_invalid_routes_and_replay_inputs():
    m, rows, pair = pulse_case()
    prob = fit.prepare(m, rows, [], [])
    with pytest.raises(ValueError, match="existing lag"):
        fit.fit_cell(prob, -0.8, None, pair)
    with pytest.raises(ValueError, match="Unknown product route"):
        fit.fit_cell(prob, -0.8, None, pair, route="reaction")
    for poly, d in [([[1, 1]], 1.0), ([[1, 1, 1]], 0.0), ([[0, np.nan, 0]], 1.0)]:
        with pytest.raises(ValueError, match="finite quadratic"):
            fit.response_columns([0, 1], poly, 0.0, d)
    with pytest.raises(ValueError, match="memory product"):
        fit.forecast(
            m | {"quadratic_memory": pair | {"inputs": ["y", "v"], "coefficient": 0.0}},
            rows[0]["time"],
            0.0,
            rows[0]["supplied"],
        )
