"""The state-space baseline: exact starts, exact inputs, honest selection and logs."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import folds, release
from scripts.benchmark_expansion import invented_example
from scripts.state_space_baseline import model, run, training
from scripts.state_space_baseline.model import Layout, simulate
from scripts.state_space_baseline.training import Events, Scaling, Settings, fit

QUICK = Settings(
    latent=(0, 1),
    folds=2,
    starts=2,
    hidden=4,
    readout=2,
    linear_horizons=((1, 30),),
    horizons=((1, 15),),
)


def _random(m, seed=0, size=0.3):
    p = size * np.random.default_rng(seed).standard_normal(m.size)
    p[m.blocks["A"][0]] -= np.eye(m.states).ravel()  # decaying modes
    return p


def _inputs(events=3, inputs=2, knots=21, seed=1):
    return np.random.default_rng(seed).uniform(-1, 1, (events, inputs, knots))


def _twice(u):
    return np.concatenate([u, u**2], axis=1)


# --------------------------------------------------------------------------- the model
def test_sensitivities_are_the_derivatives_of_the_rollout():
    m = Layout(outputs=2, latent=2, features=4, hidden=3, readout=2)
    p, u, steps = _random(m), _inputs(), np.full(20, 0.1)
    start = np.array([[0.1, -0.4], [1.0, 0.2], [-0.3, 0.0]])

    def outputs(q):
        return simulate(m, q, start, u, steps, _twice, 2)

    o, slopes = simulate(m, p, start, u, steps, _twice, 2, True)
    assert np.array_equal(o, outputs(p))
    for k in range(m.size):
        step = np.zeros(m.size)
        step[k] = 1e-6
        numeric = (outputs(p + step) - outputs(p - step)) / 2e-6
        assert np.allclose(numeric, slopes[..., k], atol=1e-7)


def test_every_forecast_starts_at_the_observed_output_for_any_parameters():
    m = Layout(1, 2, 2, 5, 3)
    start = np.array([[0.7], [-1.2], [3.0]])
    for seed in range(5):
        p = _random(m, seed, size=2.0)
        o = simulate(m, p, start, _inputs(inputs=1), np.full(20, 0.01), _twice)
        assert np.array_equal(o[:, :, 0], start)


def test_the_latent_start_is_one_shared_parameter():
    """Two events with the same start and input get the same forecast."""
    m = Layout(1, 3, 2, 4, 2)
    u = np.repeat(_inputs(events=1, inputs=1), 2, axis=0)
    o = simulate(m, _random(m), np.full((2, 1), 0.4), u, np.full(20, 0.1), _twice)
    assert np.array_equal(o[0], o[1])
    assert m.get(_random(m), "z0").shape == (3,)


def test_the_input_is_the_interpolant_through_every_knot():
    """An adaptive solver restarted at each corner gives the same outputs."""
    m, steps = Layout(1, 1, 2, 3, 2), np.array([0.1, 0.4, 0.2, 0.1, 0.7, 0.3])
    p, u = _random(m), _inputs(events=1, inputs=1, knots=7)
    start = np.array([[0.5]])
    fine = simulate(m, p, start, u, steps, _twice, 64)
    z0, first = m.get(p, "z0")[None], _twice(u[:, :, 0])
    x = np.concatenate([start - model._readout(m, p, z0, first, False), z0], axis=1)[0]
    for i, h in enumerate(steps):

        def rate(t, state, i=i, h=h):
            now = u[:, :, i] + t / h * (u[:, :, i + 1] - u[:, :, i])
            return model._rates(m, p, state[None], _twice(now), False)[0]

        x = solve_ivp(rate, (0, h), x, rtol=1e-11, atol=1e-13).y[:, -1]
        last = _twice(u[:, :, i + 1])
        o = x[:1] + model._readout(m, p, x[None, 1:], last, False)[0]
        assert np.allclose(fine[0, :, i + 1], o, atol=1e-9)


def test_a_diverging_model_returns_nothing():
    m = Layout(1, 0, 2, 0, 0)
    p = np.zeros(m.size)
    p[m.blocks["A"][0]] = 50.0
    assert simulate(m, p, np.ones((1, 1)), _inputs(1, 1), np.ones(20), _twice) is None
    steady = training._stable(m, p)
    assert m.get(steady, "A")[0, 0] == pytest.approx(-training.SLOWEST)


# ------------------------------------------------------------------------- the scaling
def test_constrained_outputs_stay_positive_and_grow_linearly():
    rng = np.random.default_rng(0)
    y = np.exp(rng.standard_normal((4, 1, 50)))
    events = Events(
        tuple("abcd"),
        np.arange(50.0),
        rng.uniform(0, 100, (4, 1, 50)),
        y,
        ("y",),
        ("positive",),
    )
    scaling = Scaling.fit(events, linear=False)
    o = (scaling._link(scaling.kept, scaling.sd, y) - scaling.middle[:, None]) / (
        scaling.spread[:, None]
    )
    again, slope = scaling.physical(o)
    assert np.allclose(again, y, rtol=1e-12)
    up, down = (scaling.physical(o + d)[0] for d in (1e-6, -1e-6))
    assert np.allclose(slope, (up - down) / 2e-6, rtol=1e-6)
    wild, _ = scaling.physical(np.array([[[-40.0, 0.0, 1e6]]]))
    assert np.all(wild > 0) and wild.max() < 1e8  # an exponential link would overflow
    assert not Scaling.fit(events, linear=True).kept.any()
    with pytest.raises(ValueError, match="breaks the value constraint"):
        scaling.start(np.array([[-1.0]]))


def test_the_scales_come_from_the_fitting_events_only():
    events = _events("rod")
    part = events.take([0, 1])
    changed = replace(events, outputs=events.outputs.copy())
    changed.outputs[3] *= 100
    a, b = (Scaling.fit(e.take([0, 1]), False) for e in (events, changed))
    assert np.array_equal(a.sd, b.sd) and np.array_equal(a.sd, part.outputs.std((0, 2)))


# ------------------------------------------------------------------------- the fitting
def _events(name, outputs=None):
    system = invented_example.SYSTEMS[name]
    rows = invented_example.packet(system).train["rows"]
    chosen = outputs or list(system["outputs"])
    return Events.from_rows(rows, {k: system["outputs"][k] for k in chosen})


def test_a_linear_system_is_recovered_and_predicts_other_events():
    events, held = _events("rod"), invented_example.SYSTEMS["rod"]["test"]
    found = fit(events, 0, 0, replace(QUICK, latent=(0,)), linear=True)
    assert found.loss < 1e-6
    names = [n for n in held if n.startswith("test_")]
    truth = np.array(
        [invented_example.solve(invented_example._rod(1.0), *held[n]) for n in names]
    )
    future = replace(
        events,
        names=tuple(names),
        inputs=np.array([[held[n][0]] for n in names]),
        outputs=truth,
    )
    sd = events.outputs.std(axis=(0, 2))
    assert training.errors(training.rollout(found, future, 4), future, sd).max() < 1e-4


def test_a_hidden_state_is_needed_where_one_is_hidden():
    """Only the back end of the rod is measured; its front end feeds it.

    The fourth event starts with another front end, which this baseline cannot know.
    """
    events = _events("rod", ["back"]).take([0, 1, 2])
    none, one = (fit(events, z, 1, QUICK, linear=True).loss for z in (0, 1))
    assert one < 1e-5 < 1e-3 < none


def test_a_nonlinear_fit_starts_from_the_linear_one_and_does_not_get_worse():
    events = _events("tank")
    linear = replace(QUICK, horizons=((1, 0),))
    assert fit(events, 1, 0, QUICK).loss <= fit(events, 1, 0, linear).loss * 1.01


def test_the_same_seed_gives_the_same_fit():
    events = _events("tank")
    a, b, c = (fit(events, 1, s, QUICK) for s in (0, 0, 1))
    assert np.array_equal(a.parameters, b.parameters)
    assert not np.array_equal(a.parameters, c.parameters)
    assert a.effort.sensitivity_passes >= a.effort.iterations > 0


def test_thinned_or_mixed_clocks_are_refused():
    rows = invented_example.packet(invented_example.SYSTEMS["tank"]).train["rows"]
    for change in ({"observed": [True]}, {"time": [0.0]}):
        with pytest.raises(ValueError, match="complete readings on one clock"):
            Events.from_rows([rows[0], rows[1] | change], {"level": "positive"})


# ------------------------------------------------------------------------ the forecast
def test_the_step_is_refined_until_it_no_longer_matters():
    """A stiff decay needs more than one step per interval."""
    events = _events("tank")
    found = fit(events, 0, 0, replace(QUICK, latent=(0,)), linear=True)
    p = found.parameters.copy()
    p[found.layout.blocks["A"][0]] = -40.0
    stiff, numerics = run.forecast(replace(found, parameters=p), events)
    assert all(n["refine"] > 2 for n in numerics.values())
    assert all(n["gap_sd"] <= run.STEP_GAP for n in numerics.values())
    assert all("targets" in e for e in stiff.values())
    p[found.layout.blocks["A"][0]] = 3.0
    lost, _ = run.forecast(replace(found, parameters=p), events)
    assert all(set(e) == {"failed"} for e in lost.values())  # no replacement curve


# ----------------------------------------------------------------- choice and whole run
def _fake(out, latent, fold, start, loss, held):
    job = run.Job("packet_x", "all", "linear", latent, fold, start)
    seal(out / job.path, {"loss": loss, "held_out": held})


def test_starts_are_chosen_by_training_loss_and_sizes_by_held_out_events(tmp_path):
    settings = replace(QUICK, latent=(0, 1, 2))
    for latent, loss, error in ((0, 1.0, 0.5), (1, 0.1, 0.2), (2, 0.01, 0.2)):
        for fold in (0, 1):
            _fake(tmp_path, latent, fold, 0, loss, {f"e{fold}": error})
            _fake(tmp_path, latent, fold, 1, loss * 2, {f"e{fold}": 0.0})  # tempting
    found = run.choose(tmp_path, "packet_x", "all", "linear", settings)
    assert found["latent"] == 1  # equal errors go to the smaller size
    assert found["folds"]["2"]["mean_error"] == pytest.approx(0.2)


def test_a_size_that_loses_events_ranks_behind_one_that_does_not(tmp_path):
    for fold in (0, 1):
        _fake(tmp_path, 0, fold, 0, 1.0, {f"e{fold}": 9.0})
        _fake(tmp_path, 0, fold, 1, None, {f"e{fold}": None})
        good = {f"e{fold}": 0.1 if fold else None}
        _fake(tmp_path, 1, fold, 0, 0.1, good)
        _fake(tmp_path, 1, fold, 1, None, good)
    found = run.choose(tmp_path, "packet_x", "all", "linear", QUICK)
    assert found["latent"] == 0 and found["folds"]["1"]["failed_events"] == 1


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """Two invented packets, invented halves, and a complete small run."""
    root, halves = tmp_path_factory.mktemp("ssm"), {}
    for name, system in invented_example.SYSTEMS.items():
        folder = release.write_learner(
            root / "packets", invented_example.packet(system)
        )
        names = [f"train_{i:02d}" for i in range(1, 5)]
        a, b = names[:3], [names[0], names[3]]
        halves[name] = {"packet": folder.name}
        for half, chosen in (("A", a), ("B", b)):
            omitted = [n for n in names if n not in chosen]
            halves[name][half] = {"fit": chosen, "forecast": omitted}
    path = root / "halves.json"
    path.write_text(json.dumps({"protocol": folds.PROTOCOL, "halves": halves}))
    run.run(root / "packets", path, root / "out", QUICK, 2)
    return root, path, run.report(root / "packets", path, root / "out")


def test_a_run_reports_every_method_with_its_coverage_and_effort(whole):
    root, _, rows = whole
    assert [(r["system"], r["method"]) for r in rows].count(("tank", "linear")) == 1
    assert len(rows) == 2 * 3
    for r in rows:
        assert (r["replay_events"], r["omitted_events"]) == (4, 3)  # one and two pooled
        assert r["replay_valid"] == 4
    found = {(r["system"], r["method"]): r for r in rows}
    for system in ("tank", "rod"):
        assert (
            found[system, "linear"]["replay_nmse"]
            < 1e-4
            < found[system, "persistence"]["replay_nmse"]
        )
        assert found[system, "state_space"]["largest_step_gap_sd"] <= run.STEP_GAP
    fits = len(list((root / "out" / "fits").rglob("*.json")))
    cells = 2 * len(run.SUBSETS) * len(run.ARMS)
    per_cell = len(QUICK.latent) * QUICK.folds * QUICK.starts + run.REFITS
    assert fits == cells * per_cell
    text = (root / "out" / "effort.csv").read_text().splitlines()
    assert len(text) == fits + 1 and "seconds" in text[0]


def test_an_interrupted_run_continues_and_another_plan_is_refused(whole):
    root, halves, _ = whole
    out = root / "out"
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    lost = next((out / "forecasts").rglob("*.json"))
    lost.unlink()
    run.run(root / "packets", halves, out, QUICK, 2)
    run.report(root / "packets", halves, out)
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
    with pytest.raises(ValueError, match="sealed artifact differs"):
        run.run(root / "packets", halves, out, replace(QUICK, ridge=1e-3), 2)


def test_folds_split_whole_events_inside_the_fitting_subset(whole):
    root, halves, _ = whole
    record = json.loads(halves.read_text())["halves"]["tank"]
    for subset, members in (("A", record["A"]["fit"]), ("B", record["B"]["fit"])):
        held = []
        for fold in range(QUICK.folds):
            job = run.Job(record["packet"], subset, "linear", 0, fold, 0)
            found = read_seal(root / "out" / job.path)
            assert not set(found["held_out"]) & set(found["fitting_events"])
            assert set(found["held_out"]) | set(found["fitting_events"]) == set(members)
            held += found["held_out"]
        assert sorted(held) == sorted(members)  # each event is held out once


# ------------------------------------------------------------------------ independence
def test_the_model_and_its_fitting_share_no_code_with_the_project():
    """Only the runner reads packets and uses the benchmark's checks and scores."""
    for module in (model, training):
        tree = ast.parse(Path(module.__file__).read_text())
        names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        names |= {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
        }
        assert not any(n and n.startswith("autoformalism") for n in names)
        own = {n for n in names if n and n.startswith("scripts")}
        assert own <= {"scripts.state_space_baseline.model"}
    used = Path(run.__file__).read_text()
    for private in ("holdout", "consequences", "systems", "simulate import", "answers"):
        assert f"expansion.{private}" not in used and f"import {private}" not in used
