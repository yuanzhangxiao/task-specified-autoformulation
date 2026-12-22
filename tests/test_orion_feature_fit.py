"""Synthetic regression checks for the optional training-only feature refit."""

import json

import numpy as np
import pytest

from autoformalism.research import fit_contrasts, fit_protection
from scripts import orion_feature_fit as solver
from scripts.coupled_revision import numeric, review
from scripts.protected_rehearsal import response, shapes
from tests.test_protected_rehearsal_nominate import example


def _row(name, t, **targets):
    return {
        "trajectory_id": name,
        "time": t.tolist(),
        "targets": {k: v.tolist() for k, v in targets.items()},
    }


def _report(rows, pred):
    names = list(rows[0]["targets"])
    scale = {
        n: float(np.std(np.concatenate([r["targets"][n] for r in rows]))) for n in names
    }
    records, views, events = [], [], {}
    offset = 0
    for i, r in enumerate(rows):
        event = r["trajectory_id"]
        curve = pred[offset : offset + len(r["time"])]
        offset += len(curve)
        view = {n: curve[:, j].tolist() for j, n in enumerate(names)}
        views.append(
            {
                "time": r["time"],
                "observed": r["targets"],
                "predicted": view,
                "trajectory_id": event,
            }
        )
        events[event] = {}
        for j, n in enumerate(names):
            y = r["targets"][n]
            records.append(
                {
                    "row": i,
                    "output": j,
                    "tests": shapes.trace(r["time"], y, view[n], scale[n]),
                }
            )
            events[event][n] = float(np.mean(((curve[1:, j] - y[1:]) / scale[n]) ** 2))
    targets = {n: float(np.mean([x[n] for x in events.values()])) for n in names}
    contrasts = {"scope": "synthetic", "pairs": []}
    if rows[0].get("inputs"):
        drivers = list(rows[0]["inputs"])
        contrasts = fit_contrasts.assess(
            {"external_inputs": drivers, "required_inputs": drivers, "targets": names},
            rows,
            views,
            scale,
        )
    return {
        "events": events,
        "per_target": targets,
        "nmse": float(np.mean(list(targets.values()))),
        "shapes": records,
        "contrasts": contrasts,
        "reasons": [],
        "landmarks": [],
    }


def _run(rows, origin, jac, focus, *, limit=36):
    anchor = _report(rows, origin)
    args = {"focus": focus, "references": [anchor], "limit": limit}
    seen = []

    def evaluate(z):
        seen.append(None if z is None else z.tolist())
        return (origin if z is None else origin + jac @ z), jac

    names = list(rows[0]["targets"])
    result = solver.solve(rows, names, evaluate, **args)
    assert 1 <= result["calls"] == len(seen) <= min(limit, 36)
    assert seen[0] is None
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert len(result["checkpoints"]) <= 3
    assert len(set(map(tuple, result["checkpoints"]))) == len(result["checkpoints"])
    for z, score in zip(
        result["checkpoints"], result["diagnostics"]["scores"], strict=True
    ):
        assert z in seen and 0 < np.max(np.abs(z)) <= 1
        after = _report(rows, origin + jac @ z)
        assert not shapes.lost(anchor, after)
        assert not fit_protection.violations(anchor, after)
        for n in names:
            assert (
                max(x[n] for x in after["events"].values())
                <= max(x[n] for x in anchor["events"].values())
                + fit_protection.ROUND_OFF
            )
        assert score["hits"] == sum(
            next(
                r
                for r in after["shapes"]
                if (r["row"], r["output"]) == (k["row"], k["output"])
            )["tests"][k["key"]]["ok"]
            for k in focus
        )
    return result


def _focus(*keys, row=0, output=0):
    return [{"row": row, "output": output, "key": k} for k in keys]


@pytest.mark.parametrize(
    "unit,clock,label",
    [(1.0, 1.0, "high"), (-0.003, 20.0, "low"), (1000.0, 0.03, "high")],
)
def test_timing_moves_despite_passing_peak_height(unit, clock, label):
    t = np.linspace(0, 1, 41)
    y = unit * 4 * t * (1 - t)
    p = y * (1 + 0.8 * (2 * t - 1))
    rows = [_row("window", clock * t + 2, flux=y)]
    tests = _report(rows, p[:, None])["shapes"][0]["tests"]
    assert tests[label + "_level"]["ok"] and tests[label + "_extreme"]["ok"]
    args = rows, p[:, None], (y - p)[:, None, None], _focus(label + "_time")
    result = _run(*args)
    assert result["diagnostics"]["scores"][0]["hits"] == 1
    assert result == _run(*args)


@pytest.mark.parametrize("sign,label", [(1, "high"), (-1, "low")])
def test_no_turn_can_pass_both_measured_swings(sign, label):
    t = np.arange(41.0)
    y = sign * np.interp(t, [0, 8, 16, 28, 40], [0.45, 0.8, 0.1, 1, 0])
    p = sign * np.interp(t, [0, 8, 16, 28, 40], [0.45, 0.4, 0, 1, 0])
    rows = [_row("sample", t, brightness=y)]
    tests = _report(rows, p[:, None])["shapes"][0]["tests"]
    assert all(tests[f"{label}_swing_{i}"]["ok"] for i in ("first", "second"))
    assert tests[label + "_own_first"]["predicted"] is None
    keys = [
        label + "_" + k for k in ("turn1", "turn2", "turn3", "own_first", "own_second")
    ]
    result = _run(rows, p[:, None], (y - p)[:, None, None], _focus(*keys))
    assert result["diagnostics"]["scores"][0]["hits"] == 5
    assert result["diagnostics"]["response"] == "fit_grid_adequate"


def test_predicted_trough_moves_while_observed_interval_passes():
    t = np.arange(61.0)
    y = np.interp(t, [0, 10, 20, 40, 60], [0, 4, 3, 6, 1])
    p = y.copy()
    p[21] = 1.4
    rows = [_row("event", t, reading=y)]
    tests = _report(rows, p[:, None])["shapes"][0]["tests"]
    assert tests["high_swing_first"]["ok"] and tests["high_turn2"]["ok"]
    result = _run(rows, p[:, None], (y - p)[:, None, None], _focus("high_own_first"))
    assert result["diagnostics"]["scores"][0]["hits"] == 1


def test_first_turn_is_too_early_despite_correct_depth():
    t = np.arange(61.0)
    y = np.interp(t, [0, 10, 24, 40, 60], [0.2, 0.75, 0.1, 1, 0])
    p = np.interp(t, [0, 2, 24, 40, 60], [0.2, 0.75, 0.1, 1, 0])
    rows = [_row("trace", t, clock=y)]
    tests = _report(rows, p[:, None])["shapes"][0]["tests"]
    assert [key for key, v in tests.items() if not v["ok"]] == ["high_turn1"]
    result = _run(rows, p[:, None], (y - p)[:, None, None], _focus("high_turn1"))
    best = result["diagnostics"]["scores"][0]
    assert best["complete_cells"] == 1 and best["nmse"] < 1e-7


def test_repeated_features_different_event_lengths_and_a_tied_peak():
    rows, observed, predicted = [], [], []
    for n in (41, 65):
        t = np.linspace(0, 1, n)
        y = 4 * t * (1 - t)
        p = y.copy()
        p[n // 2 - 1] = y.max()
        rows.append(_row(f"event_{n}", t, level=y))
        observed.extend(y)
        predicted.extend(p)
    origin = np.array(predicted)[:, None]
    jac = (np.array(observed)[:, None] - origin)[:, :, None]
    focus = _focus("high_time", row=1) + _focus("high_time")
    result = _run(rows, origin, jac, focus)
    assert result["diagnostics"]["scores"][0]["complete_cells"] == 2
    assert result == _run(rows, origin, jac, focus[::-1])


def test_failed_swing_end_and_both_amplitude_tests_on_one_trace():
    t = np.arange(41.0)
    y = np.interp(t, [0, 8, 16, 28, 40], [0, 0.8, 0.1, 1, 0])
    p = 0.25 * y
    p[-1] = -0.35
    keys = [
        "high_swing_first",
        "high_swing_second",
        "high_extreme",
        "high_level",
        "end",
    ]
    result = _run(
        [_row("trial", t, value=y)],
        p[:, None],
        (y - p)[:, None, None],
        _focus(*keys),
        limit=2,
    )
    assert result["diagnostics"]["scores"][0]["hits"] == 5


def test_shared_coordinate_hurts_companion_worst_cell():
    t = np.linspace(0, 1, 21)
    rows = [_row("east", t, speed=t, height=t), _row("west", t, speed=2 * t, height=t)]
    origin = np.vstack((np.c_[t, t], np.c_[t, 1.1 * t]))
    jac = np.zeros((len(origin), 2, 2))
    jac[len(t) :, 0, :] = t[:, None]
    jac[len(t) :, 1, 0] = 0.01 * t
    for n in (1, 2):
        result = _run(rows, origin, jac[:, :, :n], _focus("end", row=1))
        assert all(z[0] < 1e-4 for z in result["checkpoints"])
        if n == 1:
            assert result["diagnostics"]["response"] == "unresolved"
        else:
            assert result["checkpoints"][0][1] > 0.95


def test_good_rare_contrast_constrains_both_trajectories():
    t = np.linspace(0, 1, 41)
    rows = [
        _row(f"train_{i:03d}", t, out=(1 + i * 0.1) * t)
        | {"inputs": {"drive": (i * t).tolist()}, "covariates": {}, "auxiliaries": {}}
        for i in (0, 1)
    ]
    origin = np.r_[0.6 * t, 0.7 * t][:, None]
    jac = np.zeros((len(origin), 1, 2))
    jac[: len(t), 0, 0] = 0.4 * t
    jac[len(t) :, 0, 1] = 0.4 * t
    result = _run(rows, origin, jac, _focus("end"))
    assert result["diagnostics"]["responses"] == 1
    z = result["checkpoints"][0]
    assert min(z) > 0.9
    for a, b in result["checkpoints"]:
        assert abs(a - b) * 0.4 <= 0.001


def test_losing_a_timing_success_blocks_better_end_and_lower_nmse():
    t = np.linspace(0, 1, 41)
    y = 4 * t * (1 - t)
    rows = [_row("sample", t, level=y)]
    p = y.copy()
    p[-1] = -0.75
    # Moving the last point towards the measurement pushes an earlier
    # shoulder above the maximum before the end tolerance can be reached.
    change = np.zeros_like(t)
    change[-1] = 0.75
    change[13] = 0.35
    result = _run(rows, p[:, None], change[:, None, None], _focus("end"))
    assert result["diagnostics"]["rejected"]["protection"] > 0
    assert result["diagnostics"]["response"] == "unresolved"
    assert result["checkpoints"]


def test_failed_trials_count_and_never_return_unmeasured_steps():
    t = np.linspace(0, 1, 12)
    rows = [_row("early", t, level=t)]
    origin = np.zeros((len(t), 1))
    jac = t[:, None, None]
    anchor = _report(rows, origin)
    calls = []

    def invalid(z):
        calls.append(z)
        if z is None:
            return origin, jac
        raise ArithmeticError("outside domain")

    result = solver.solve(
        rows, ["level"], invalid, focus=_focus("end"), references=[anchor], limit=4
    )
    assert result["calls"] == len(calls) == 4
    assert result["diagnostics"]["rejected"] == {"arithmetic": 3}
    assert result["checkpoints"] == []
    for n in (0, 1):
        result = _run(rows, origin, np.zeros((len(t), 1, n)), _focus("end"), limit=100)
        assert result["calls"] == 1
        assert result["diagnostics"]["limit"] == 36
        assert result["diagnostics"]["response"] == "unresolved"


def test_invalid_focus_wrong_training_scope_and_stale_feature_fail_closed():
    t = np.linspace(0, 1, 21)
    rows = [_row("case", t, x=t)]
    anchor = _report(rows, np.zeros((len(t), 1)))

    def fail(_):
        pytest.fail("invalid requests should not spend the rollout budget")

    for focus in (
        [],
        _focus("missing"),
        _focus("end", output=-1),
        _focus("end", "end"),
        _focus("end", row=True),
    ):
        with pytest.raises(ValueError):
            solver.solve(rows, ["x"], fail, focus=focus, references=[anchor])
    with pytest.raises(ValueError, match="training"):
        solver.solve(
            [rows[0] | {"split": "test"}],
            ["x"],
            fail,
            focus=_focus("end"),
            references=[anchor],
        )
    with pytest.raises(ValueError, match="protected"):
        solver.solve(
            rows,
            ["x"],
            fail,
            focus=_focus("end"),
            references=[_report(rows, t[:, None])],
        )
    anchor["shapes"][0]["tests"]["end"]["observed"] += 1
    with pytest.raises(ValueError, match="Stale"):
        solver.solve(rows, ["x"], fail, focus=_focus("end"), references=[anchor])


def test_nonfinite_and_undefined_baselines():
    t = np.linspace(0, 1, 12)
    rows = [_row("early", t, reading=t)]
    y = np.zeros((len(t), 1))
    jac = np.full((*y.shape, 1), np.nan)
    anchor = _report(rows, y)
    for flat in (False, True):
        if flat:
            rows[0]["targets"]["reading"] = [1.0] * len(t)
        result = solver.solve(
            rows,
            ["reading"],
            lambda _: (y, jac),
            focus=_focus("end"),
            references=[anchor],
        )
        assert result["calls"] == int(not flat)
        assert result["checkpoints"] == []
        assert result["diagnostics"]["stop"] == (
            "undefined_normalization" if flat else "invalid_origin"
        )
        json.dumps(result, allow_nan=False)


def test_zero_initialized_new_gain_recovers_on_two_independent_replays():
    """Synthetic coupled ODE with a missing input, using the actual engine."""
    study, grid, _, parent, _ = example()
    report = parent["review"]["report"]
    focus = [
        {"row": r["row"], "output": r["output"], "key": k}
        for r in report["shapes"]
        for k, item in r["tests"].items()
        if not item["ok"] and k.endswith(("_level", "_extreme"))
    ]
    offer = {
        "route": {"kind": "direct", "driver": "b", "port": 0, "scale": 1.0},
        "start": [0.0],
        "radii": [2.0],
    }
    transform = response.Transform(study, grid, parent, [], offer)
    result = solver.solve(
        study.rows, study.team.law.targets, transform, focus=focus, references=[report]
    )
    assert transform.engine.calls == result["calls"] <= 36
    assert len(focus) == result["diagnostics"]["scores"][0]["hits"] == 2
    model = transform.model(result["checkpoints"][0])
    assert model["point"][-1] == pytest.approx(1.0, abs=2e-4)
    checked = transform.study.review(model, grid)
    assert not checked["problems"]
    for key in ("check", "fine"):
        replay = numeric.replay(transform.study.team, model, grid[key])
        after = transform.study.report(model, replay)
        assert not review.lost(report, after) and not shapes.lost(report, after)
        assert all(v["ok"] for r in after["shapes"] for v in r["tests"].values())
