"""Training-only analytic controls for independent paired-response recovery."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import fit_contrasts
from scripts.orion_response_fit import solve


def _row(i, t, channels, **inputs):
    return {
        "trajectory_id": f"train_{i}",
        "time": t.tolist(),
        "targets": {k: v.tolist() for k, v in channels.items()},
        "inputs": {k: v.tolist() for k, v in inputs.items()},
        "auxiliaries": {},
        "covariates": {},
    }


def _review(rows, targets, forecast):
    drivers = list(rows[0]["inputs"])
    contract = {
        "targets": targets,
        "external_inputs": drivers,
        "required_inputs": drivers,
    }
    scales = {
        k: float(np.std(np.concatenate([r["targets"][k] for r in rows])))
        for k in targets
    }
    curves = []
    n = 0
    for r in rows:
        stop = n + len(r["time"])
        curves.append(
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "predicted": dict(
                    zip(targets, forecast[n:stop].T.tolist(), strict=True)
                ),
            }
        )
        n = stop
    return fit_contrasts.assess(contract, rows, curves, scales)


@pytest.mark.parametrize("unit,order", [(1.0, [1, 2]), (-1e-5, [2, 1]), (1e4, [2, 1])])
def test_recover_two_active_schedules_on_irregular_grid(unit, order):
    t = np.linspace(0, 2, 25) ** 2
    tau = np.maximum(t - t[2], 0)
    names = ["observed"]
    truth = [0.4, 0.35]

    def model(d, z):
        u = np.exp(z[0]) * tau
        e = np.exp(-u)
        b = unit * d
        y = b * (0.65 + z[1]) * (1 - e)
        jac = np.c_[b * (0.65 + z[1]) * u * e, b * (1 - e)]
        return y[:, None], jac[:, None, :]

    rows = [
        _row(i, t, {names[0]: model(i, truth)[0].ravel()}, drive=i * (t >= t[2]))
        for i in order
    ]
    for r, d in zip(rows, order, strict=True):
        r["auxiliaries"] = {"gauge": (d * t).tolist()}
    seen = []

    def evaluate(z):
        seen.append(None if z is None else tuple(z))
        if z is None:
            z = np.zeros(2)
        assert z.shape == (2,) and np.max(abs(z)) <= 1
        parts = [model(i, z) for i in order]
        return tuple(np.concatenate(v) for v in zip(*parts, strict=True))

    focus = _review(rows, names, evaluate(None)[0])["pairs"][0]
    assert focus["changed_auxiliaries"] == ["gauge"]
    assert focus["start"] == 2
    seen.clear()
    out = solve(rows, names, evaluate, focus=focus)
    assert 1 < out["calls"] == len(seen) <= 36
    choices = out["checkpoints"]
    assert seen[0] is None and all(x is not None for x in seen[1:])
    assert 1 <= len(set(map(tuple, choices))) == len(choices) <= 3
    assert all(tuple(z) in seen and any(z) for z in choices)
    assert choices[0] == pytest.approx(truth, abs=1e-5)
    assert json.loads(json.dumps(out, allow_nan=False)) == solve(
        rows, names, evaluate, focus=focus
    )
    for z, score in zip(choices, out["diagnostics"]["scores"], strict=True):
        exact = model(1, truth)[0][2:, 0]
        replay = solve_ivp(
            lambda _, y, z=z: np.exp(z[0]) * (unit * (0.65 + z[1]) - y),
            (t[2], t[-1]),
            [0],
            t_eval=t[2:],
            atol=1e-13 * abs(unit),
            rtol=1e-12,
        )
        err = replay.y[0] - exact
        assert score["relative_rmse"] == pytest.approx(
            np.linalg.norm(err) / np.linalg.norm(exact), abs=1e-10
        )
        assert score["relative_peak_error"] == pytest.approx(
            abs(err[-1] / exact[-1]), abs=1e-10
        )


@pytest.mark.parametrize("private", [True, False])
def test_small_companion_response_on_another_pair_is_protected(private):
    # A shared gain improves the absolute fits but destroys a well resolved
    # small contrast on a different input. The extra gain starts at zero.
    x = np.linspace(0, 1, 21)
    design = [(1, 0), (0, 1), (0, 0)]
    rows = [
        _row(
            i,
            x,
            {"left": (10 + u) * x, "right": (10 + 0.001 * (u + v)) * x},
            a=u * x,
            b=v * x,
        )
        for i, (u, v) in enumerate(design)
    ]
    targets = ["right", "left"]
    base = np.vstack([np.c_[(8 + 0.001 * (u + v)) * x, 8 * x] for u, v in design])
    jac = np.concatenate(
        [
            np.stack([np.c_[0.1 * v * x, u * x], np.c_[x * 0, u * x]], axis=-1)
            for u, v in design
        ],
        axis=0,
    )[:, :, : 1 + int(private)]

    def evaluate(z):
        return base if z is None else base + jac @ z, jac

    parent = _review(rows, targets, base)
    focus = next(
        p for p in parent["pairs"] if p["driver"] == "a" and p["target"] == "left"
    )
    assert fit_contrasts.regressions(
        parent, _review(rows, targets, base + jac[:, :, 0])
    )
    out = solve(rows, targets, evaluate, focus=focus)
    assert out["checkpoints"]
    if private:
        assert out["checkpoints"][0][1] > 0.999
    for z in out["checkpoints"]:
        trial = _review(rows, targets, evaluate(z)[0])
        assert not fit_contrasts.regressions(parent, trial)
        assert abs(z[0]) <= 0.000091


def _linear():
    x = np.arange(6.0)
    rows = [_row(i, x, {"level": (10 + i) * x}) for i in [0, 1]]
    f = {
        "on": "train_1",
        "off": "train_0",
        "start": 1,
        "target": "level",
        "peak_time": 5.0,
        "observed": 5.0,
        "informative": True,
    }
    return rows, f, np.tile(x, 2)[:, None], np.r_[0 * x, x][:, None, None]


def test_small_level_tradeoff_and_common_mode_cannot_fake_recovery():
    rows, focus, x, jac = _linear()
    base = 14 * x
    out = solve(
        rows,
        ["level"],
        lambda z: (base if z is None else base + jac @ z, jac),
        focus=focus,
    )
    stats = out["diagnostics"]
    assert out["checkpoints"][0][0] > 0.01
    for s in stats["scores"]:
        assert (
            stats["reference"]["nmse"]
            < s["nmse"]
            <= (1.005 * stats["reference"]["nmse"] + 1e-10)
        )
        assert s["relative_peak_error"] < 1
    # A common shift can repair absolute bias but cannot change the pair.
    common = x[:, :, None]
    out = solve(
        rows,
        ["level"],
        lambda z: (base if z is None else base + common @ z, common),
        focus=focus,
    )
    assert not out["checkpoints"]


def test_right_sign_is_protected_even_on_inadequate_companion_response():
    x = np.linspace(0, 1, 11)
    targets = ["quantity", "secondary"]
    rows = [
        _row(i, x, {"quantity": i * x, "secondary": (10 - i) * x}, drive=i * x)
        for i in (0, 1)
    ]
    # The second signed response is only 5% of the observed size. The
    # proposed shared gain can reduce its level error while flipping sign.
    base = np.vstack((np.c_[0 * x, 6 * x], np.c_[0 * x, 5.95 * x]))
    jac = np.vstack((np.c_[0 * x, 0 * x], np.c_[x, x]))[:, :, None]
    before = _review(rows, targets, base)
    focus, other = before["pairs"]
    assert other["sign_ok"] and not other["adequate"]
    out = solve(
        rows,
        targets,
        lambda z: (base if z is None else base + jac @ z, jac),
        focus=focus,
    )
    assert out["checkpoints"]
    for z in out["checkpoints"]:
        assert 0 < z[0] < 0.05
        assert not fit_contrasts.regressions(
            before, _review(rows, targets, base + jac @ z)
        )


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 7, 36])
def test_count_failed_callbacks_and_recover(limit):
    rows, focus, x, jac = _linear()
    seen = []

    def evaluate(z):
        seen.append(z)
        if z is not None and z[0] > 0.3:
            raise ArithmeticError("undefined")
        return 10 * x if z is None else 10 * x + jac @ z, jac

    out = solve(rows, ["level"], evaluate, focus=focus, limit=limit)
    assert out["calls"] == len(seen) <= limit
    assert bool(out["checkpoints"]) == (limit >= 4)
    assert all(0 < z[0] <= 0.3 for z in out["checkpoints"])
    if limit > 1:
        assert out["diagnostics"]["rejected"]["arithmetic"] >= 1


@pytest.mark.parametrize("case", ["nan", "invalid", "zero", "wrong", "exact", "fixed"])
def test_no_unverified_checkpoint(case):
    rows, focus, x, jac = _linear()
    seen = []

    def evaluate(z):
        seen.append(z)
        if case == "invalid":
            raise ArithmeticError
        if case == "fixed":
            return x, jac[:, :, :0]
        if case == "exact":
            return 10 * x + jac[:, :, 0], jac
        if case == "wrong":
            return 10 * x if z is None else 10 * x - jac @ z, jac
        return 10 * x, jac * (np.nan if case == "nan" else 0)

    out = solve(rows, ["level"], evaluate, focus=focus)
    assert not out["checkpoints"] and out["calls"] == len(seen)
    json.dumps(out, allow_nan=False)


def test_negative_first_tied_extremum_and_suffix_only():
    t = np.array([0.0, 0.1, 1.5, 1.9, 2.2, 3.8, 4.1])
    change = np.array([0.0, 0.0, 0.0, -3.0, -1.0, 3.0, 0.5])
    rows = [_row(i, t, {"readout": i * change}, cmd=i * (t >= 1.5)) for i in (0, 1)]
    base = np.zeros((2 * len(t), 1))
    # A large discrepancy before the input changes cannot define the peak.
    base[len(t) + 1, 0] = -5
    focus = _review(rows, ["readout"], base)["pairs"][0]
    assert focus["observed"] == -3.0 and focus["peak_time"] == 1.9
    jac = np.r_[np.zeros_like(change), change][:, None, None]
    out = solve(
        rows,
        ["readout"],
        lambda z: (base if z is None else base + jac @ z, jac),
        focus=focus | {"predicted": 999.0},
    )
    assert out["diagnostics"]["reference"]["relative_rmse"] == pytest.approx(1)
    assert out["diagnostics"]["reference"]["relative_peak_error"] == pytest.approx(1)
    assert out["checkpoints"][0][0] == pytest.approx(1, abs=1e-5)


def test_preserve_an_already_successful_extremum_on_another_grid():
    rows, focus, x, jac = _linear()
    t = np.arange(9.0)
    pulse = np.maximum(1 - abs(t - 4) / 2, 0)
    rows.append(_row(2, t, {"level": pulse}))
    # At the peak the reference is accurate. Away from the peak it has a
    # large offset. Raising the peak would barely change the event loss.
    v = np.where(t == 0, 0.0, np.where(t == 4, 1.0, -8.0))
    base = np.vstack((10 * x, v[:, None]))
    tangent = np.vstack((jac, pulse[:, None, None]))
    out = solve(
        rows,
        ["level"],
        lambda z: (base if z is None else base + tangent @ z, tangent),
        focus=focus,
    )
    assert out["checkpoints"]
    assert all(0 < z[0] <= 0.2 for z in out["checkpoints"])


@pytest.mark.parametrize(
    "change",
    [
        {"target": "absent"},
        {"off": "train_1"},
        {"start": -1},
        {"start": 6},
        {"start": True},
        {"peak_time": 1},
        {"observed": -5.0},
        {"rms": 100.0},
        {"informative": False},
    ],
)
def test_bad_focus_fails_before_rollout(change):
    rows, focus, _, _ = _linear()
    with pytest.raises(ValueError):
        solve(rows, ["level"], lambda z: pytest.fail("called"), focus=focus | change)


def test_unmatched_schedule_split_limit_grid_and_dimension_errors():
    rows, focus, x, jac = _linear()

    def unexpected(z):
        pytest.fail("called")

    for bad in [0, -3, True, 1.5]:
        with pytest.raises(ValueError):
            solve(rows, ["level"], unexpected, focus=focus, limit=bad)
    for badrow in [
        {"split": "test"},
        {"trajectory_id": "val_5"},
        {"time": [0, 1, 2, 3, 4, 7]},
    ]:
        with pytest.raises(ValueError):
            solve([rows[0] | badrow, rows[1]], ["level"], unexpected, focus=focus)
    with pytest.raises(ValueError, match="aligned"):
        solve(rows, ["level"], lambda z: (x[:-1], jac), focus=focus)
    for i, row in enumerate(rows):
        row["inputs"] = {"driver": [0, 0, i, i, i, i]}
    with pytest.raises(ValueError, match="schedule pair"):
        solve(rows, ["level"], unexpected, focus=focus | {"driver": "driver"})
