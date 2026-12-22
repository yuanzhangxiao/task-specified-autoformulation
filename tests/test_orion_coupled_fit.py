"""Analytic synthetic controls for the training-only coupled fitting slot."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.orion_coupled_fit import solve


def _row(name, t, **ys):
    return {
        "trajectory_id": name,
        "time": np.asarray(t).tolist(),
        "targets": {k: v.tolist() for k, v in ys.items()},
    }


def _cascade(t, drive, z):
    """Exact response and tangents for a two-compartment cascade."""
    u = np.exp(z[0]) * t
    e = np.exp(-u)
    final = drive * (1 + z[1])
    basis = np.c_[1 - e, 1 - (1 + u) * e]
    return final * basis, np.stack((final * np.c_[u * e, u**2 * e], drive * basis), -1)


@pytest.mark.parametrize("slot", [0, 1])
def test_coupled_rates_recover_and_replay_independently(slot):
    truth = [0.35, 0.25]
    grids = [(np.linspace(0, 4, n), d) for n, d in [(31, 1), (41, -1), (61, 3)]]
    units = np.array([-1e-4, 1e4])
    targets = ["far", "near"]
    rows = []
    for i, (t, drive) in enumerate(grids):
        x, y = (_cascade(t, drive, truth)[0] * units).T
        rows.append(_row(f"attempt-{i}", t, near=x, far=y))
    seen = []

    def evaluate(z):
        seen.append(None if z is None else tuple(z))
        if z is None:
            z = np.zeros(2)
        assert z.shape == (2,) and np.max(abs(z)) <= 1
        calls = [_cascade(t, drive, z) for t, drive in grids]
        y, j = (np.concatenate(parts) for parts in zip(*calls, strict=True))
        return (y * units)[:, ::-1], (j * units[:, None])[:, ::-1]

    out = solve(rows, targets, evaluate, slot=slot)
    assert 1 < out["calls"] == len(seen) <= 36 and seen[0] is None
    choices = out["checkpoints"]
    assert 1 <= len(choices) == len(set(map(tuple, choices))) <= 3
    assert all(tuple(z) in seen and any(z) for z in choices)
    assert choices[0] == pytest.approx(truth, abs=1e-6)
    stats = out["diagnostics"]
    assert stats["scores"][0]["nmse"] < 1e-12
    scale = np.std(np.vstack([_cascade(t, d, truth)[0] for t, d in grids]), axis=0)
    for z, score in zip(
        [[0, 0], *choices], [stats["reference"], *stats["scores"]], strict=True
    ):
        event_errors = []
        for t, drive in grids:

            def rhs(_, state, log_rate=z[0], a=drive * (1 + z[1])):
                x, y = state
                k = np.exp(log_rate)
                return [k * (a - x), k * (x - y)]

            replay = solve_ivp(
                rhs, (0, t[-1]), [0, 0], t_eval=t, rtol=1e-11, atol=1e-13
            )
            err = (replay.y.T - _cascade(t, drive, truth)[0]) / scale
            event_errors.append((err[1:] ** 2).mean())
        assert score["nmse"] == pytest.approx(np.mean(event_errors), abs=1e-10)
        assert score["worst"] == pytest.approx(max(event_errors), abs=1e-10)
    assert json.loads(json.dumps(out, allow_nan=False)) == solve(
        rows, targets, evaluate, slot=slot
    )


def test_protect_secondary_output_even_when_unconstrained_step_helps_mean():
    # The common gain would be useful on the first channel but spoil the
    # perfectly fitted second one. A private gain can safely fix the first.
    x = np.linspace(0, 1, 11)
    rows = [_row("sample", x, north=x, east=x)]
    jac = x[:, None, None] * [[1, 1], [1, 0]]
    base = np.c_[0.1 * x, x]

    def evaluate(z):
        return (base if z is None else base + jac @ z), jac

    out = solve(rows, ["north", "east"], evaluate)
    assert out["checkpoints"][0][1] > 0.89
    for z in out["checkpoints"]:
        error = (evaluate(z)[0] - x[:, None]) / x.std()
        assert (error[1:, 1] ** 2).mean() <= 1e-8
        assert (error[1:, 0] ** 2).mean() < ((0.9 * x[1:] / x.std()) ** 2).mean()


def test_worst_event_cannot_be_traded_for_three_other_gains():
    t = np.arange(5.0)
    rows = [_row(str(i), t, v=t) for i in range(4)]
    y = np.tile(t, 4)[:, None]
    grad = y[:, :, None]
    base = y * np.repeat([2.0, 0.25, 0.25, 0.25], 5)[:, None]

    def evaluate(z):
        return (base if z is None else base + grad @ z), grad

    # Moving in the positive direction improves overall MSE but hurts the worst.
    assert np.linalg.norm(evaluate([0.25])[0] - y) < np.linalg.norm(base - y)
    out = solve(rows, ["v"], evaluate)
    assert out["checkpoints"] == []
    assert out["diagnostics"]["reference"]["worst"] == pytest.approx(3.75)


@pytest.mark.parametrize("sign", [1, -1])
def test_repeated_missing_reversals_in_either_orientation(sign):
    t = np.arange(25)
    obs = sign * np.interp(t, [0, 6, 12, 18, 24], [0, 1, 0.2, 1.4, 0])
    shape = sign * np.maximum(0, 1 - abs(t - 12) / 6)
    rows = [_row(f"event{i}", t * 0.07, v=obs) for i in range(2)]

    def evaluate(z):
        forecast = obs + (0.9 - (0 if z is None else z[0])) * shape
        return np.tile(forecast, 2)[:, None], -np.tile(shape, 2)[:, None, None]

    out = solve(rows, ["v"], evaluate, slot=1)
    info = out["diagnostics"]
    assert info["landmark_levels"] == 6
    assert info["reference"]["reversals_retained"] == 0
    assert info["scores"][0]["reversals_retained"] == 2
    assert out["checkpoints"][0] == pytest.approx([0.9])


def test_second_slot_reduces_repeated_peak_miss_without_losing_mean():
    t = np.linspace(0, 1, 81)
    obs = np.exp(-(((t - 0.5) / 0.08) ** 2))
    ramp = 1 - np.exp(-t / 0.05)
    slope = 2 * (t - 0.5) * ramp
    rows = [_row(str(i), t, v=obs) for i in range(2)]
    jac = np.tile(np.c_[ramp, slope], (2, 1))[:, None, :]
    base = np.tile(0.5 * obs + 0.28 * slope, 2)[:, None]

    def evaluate(z):
        return (base if z is None else base + jac @ z), jac

    peak_errors = []
    for slot in (0, 1):
        out = solve(rows, ["v"], evaluate, slot=slot)
        stats = out["diagnostics"]
        assert stats["landmark_levels"] == 2
        assert stats["scores"][0]["nmse"] < stats["reference"]["nmse"]
        y = evaluate(out["checkpoints"][0])[0]
        peak_errors.append(abs(y[np.argmax(obs), 0] - obs.max()))
    assert peak_errors[1] < peak_errors[0] - 0.02


def test_retains_resolved_pair_even_when_destroying_it_lowers_the_error():
    t = np.arange(25)
    obs = np.interp(t, [0, 6, 12, 18, 24], [0, 1, 0.2, 1.4, 0])
    wild = np.maximum(0, 1 - abs(t - 12) / 6)
    rows = [_row("one", t, v=obs)]
    # Raising the trough would let the fit reduce the large level offset.
    parent = obs + (t > 0) * 2.0
    direction = (t > 0) * -2.0 + 1.4 * wild

    def evaluate(z):
        y = parent if z is None else parent + z[0] * direction
        return y[:, None], direction[:, None, None]

    out = solve(rows, ["v"], evaluate)
    assert out["diagnostics"]["reference"]["reversals_retained"] == 1
    assert out["checkpoints"]
    assert np.linalg.norm(parent + direction - obs) < np.linalg.norm(parent - obs)
    assert (parent + direction)[6] < (parent + direction)[12]
    for z in out["checkpoints"]:
        y = evaluate(z)[0][:, 0]
        assert y[6] > y[12] < y[18]


def test_no_new_recurring_miss_when_bulk_improves():
    t = np.linspace(0, 1, 61)
    obs = np.exp(-(((t - 0.5) / 0.1) ** 2))
    rows = [_row(str(i), t, v=obs) for i in range(2)]
    offset = (2 * t - 1) ** 2 * (t > 0)
    base = np.tile(obs + offset, 2)[:, None]
    jac = np.tile(-offset - 0.35 * obs, 2)[:, None, None]

    def evaluate(z):
        return (base if z is None else base + jac @ z), jac

    out = solve(rows, ["v"], evaluate)
    assert out["checkpoints"]
    assert out["diagnostics"]["reference"]["signed_misses"] == 0
    for z in out["checkpoints"]:
        assert abs(evaluate(z)[0][30, 0] - 1) <= 0.2


@pytest.mark.parametrize("limit", [1, 2, 3, 5, 6, 12, 36])
def test_budget_counts_unusable_rollouts_exactly(limit):
    t = np.linspace(0, 1, 21)
    rows = [_row("u", t, v=t)]
    calls = []

    def evaluate(z):
        calls.append(z)
        if z is None:
            return np.zeros((len(t), 1)), t[:, None, None]
        if z[0] > 0.4:
            raise ArithmeticError("outside model domain")
        return t[:, None] * z[0], t[:, None, None]

    out = solve(rows, ["v"], evaluate, limit=limit)
    assert out["calls"] == len(calls) <= limit
    assert calls[0] is None
    assert all(0 < z[0] <= 1 for z in calls[1:])
    if limit > 1:
        assert out["diagnostics"]["rejected"]["arithmetic"] > 0
    assert all(0 < z[0] <= 0.4 for z in out["checkpoints"])
    assert bool(out["checkpoints"]) == (limit >= 4)


def test_bad_tangent_must_not_be_accepted_without_actual_gain():
    t = np.arange(5.0)
    rows = [_row("u", t, v=t)]

    def evaluate(z):
        y = t * (0 if z is None else -z[0])
        return y[:, None], t[:, None, None]  # Deliberately reversed.

    out = solve(rows, ["v"], evaluate)
    assert out["checkpoints"] == []
    assert out["diagnostics"]["stop"] == "no_verified_step"


@pytest.mark.parametrize(
    "mode", ["failure", "nonfinite", "no_variables", "perfect", "flat"]
)
def test_no_false_checkpoint(mode):
    x = np.arange(6.0)[:, None]
    rows = [_row("single", x[:, 0], v=x[:, 0])]

    def evaluate(z):
        assert z is None
        if mode == "failure":
            raise ArithmeticError("undefined origin")
        if mode == "no_variables":
            return x / 2, np.empty((6, 1, 0))
        y = x if mode == "perfect" else x / 2
        return y, np.full((6, 1, 1), np.nan if mode == "nonfinite" else 0.0)

    out = solve(rows, ["v"], evaluate)
    assert out["calls"] == 1 and not out["checkpoints"]
    json.dumps(out, allow_nan=False)


def test_undefined_scale_and_contract_errors():
    t = np.arange(4.0)
    row = _row("q", t, v=t)

    def unexpected(z):
        pytest.fail("Should not invoke evaluator")

    flat = solve([_row("flat", t, v=np.ones_like(t))], ["v"], unexpected)
    assert flat["calls"] == 0 and not flat["checkpoints"]
    assert flat["diagnostics"]["stop"] == "undefined_normalization"
    for kwargs in ({"limit": 0}, {"slot": 2}, {"limit": True}, {"slot": -1}):
        with pytest.raises(ValueError):
            solve([row], ["v"], unexpected, **kwargs)
    for rows in (
        [],
        [row, row],
        [row | {"split": "validation"}],
        [row | {"trajectory_id": "test_1"}],
        [row | {"time": [0, 2, 1, 3]}],
        [row | {"targets": {}}],
    ):
        with pytest.raises(ValueError):
            solve(rows, ["v"], unexpected)
    with pytest.raises(ValueError, match="aligned"):
        solve([row], ["v"], lambda z: (t, t[:, None]))
    with pytest.raises(ValueError, match="coordinate"):
        solve(
            [row],
            ["v"],
            lambda z: (
                0 * t[:, None],
                np.tile(t[:, None, None], (1, 1, 1 if z is None else 2)),
            ),
        )


@pytest.mark.parametrize("slot", [0, 1])
def test_aggregate_overflow_cannot_escape_into_the_receipt(slot):
    t = np.array([0.0, 2.0])
    rows = [_row(str(i), t, v=t) for i in range(16)]
    y = np.tile([0.0, 5e153], 16)[:, None]
    out = solve(rows, ["v"], lambda z: (y, np.zeros((32, 1, 1))), slot=slot)
    assert out["calls"] == 1 and out["diagnostics"]["stop"] == "invalid_origin"
    json.dumps(out, allow_nan=False)


def test_complex_jacobian_is_not_silently_projected_to_real():
    t = np.arange(5.0)
    row = _row("u", t, v=t)
    out = solve([row], ["v"], lambda z: (0 * t[:, None], (1 + 1j) * t[:, None, None]))
    assert out["calls"] == 1 and out["diagnostics"]["stop"] == "invalid_origin"
