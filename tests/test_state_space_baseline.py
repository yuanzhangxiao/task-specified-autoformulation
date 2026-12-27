"""The state-space baseline: exact starts, exact inputs, honest selection and logs."""

import ast
import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import accuracy, clauses, folds, release
from autoformalism.benchmarks.expansion.submission import Contract, check_file
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from scripts.benchmark_expansion import invented_example, package
from scripts.benchmark_expansion.study import load
from scripts.state_space_baseline import (
    diagnose,
    issue,
    model,
    reference_job,
    run,
    sealed,
    training,
)
from scripts.state_space_baseline.model import Layout, simulate
from scripts.state_space_baseline.training import Events, Scaling, Settings, fit
from tests.expansion_runs import trained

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


def test_the_reference_job_is_the_same_work_every_time(monkeypatch):
    """Only its time may differ, which is what it measures."""
    a, b = (reference_job.measure(2, QUICK) for _ in range(2))
    assert a["work"] == b["work"] and a["sensitivity_passes"] == b["sensitivity_passes"]
    assert len(a["repeats"]) == 2 and a["processor_seconds"] > 0
    states = iter((0, 1))
    other = replace(QUICK, seed=1)

    def changing(events, latent, start, settings):
        return fit(events, latent, start, (settings, other)[next(states)])

    monkeypatch.setattr(reference_job, "fit", changing)
    with pytest.raises(RuntimeError, match="gave different parameters"):
        reference_job.measure(2, QUICK)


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


# ---------------------------------------------------------- tables after a finished run
@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A complete run on the public chemotaxis packet with almost no fitting."""
    root = tmp_path_factory.mktemp("finished")
    condition = next(
        c for c in package.load() if c.primary and c.system == "chemotaxis"
    )
    packet = package.learner_packet(condition, trained("chemotaxis"), 0)
    folder = release.write_learner(root / "packets", packet)
    record = json.loads(folds.REGISTERED.read_text())
    assert record["halves"]["chemotaxis"]["packet"] == folder.name
    record["halves"] = {"chemotaxis": record["halves"]["chemotaxis"]}
    halves = root / "halves.json"
    halves.write_text(json.dumps(record))
    tiny = replace(
        QUICK,
        latent=(0,),
        starts=1,
        hidden=2,
        readout=2,
        linear_horizons=((1, 2),),
        horizons=((1, 1),),
    )
    run.run(root / "packets", halves, root / "out", tiny, 2)
    return root, halves


def _replace_forecast(root, method, subset, change):
    """Give one method the true curves of all events, after some change."""
    (packet,) = (p.name for p in (root / "packets").iterdir())
    rows = release.read_learner(root / "packets" / packet).train["rows"]
    curves = {r["trajectory_id"]: dict(r["targets"]) for r in rows}
    change(curves)
    path = root / "out" / "forecasts" / method / subset / f"{packet}.json"
    value = read_seal(path)
    value["events"] = {
        r["trajectory_id"]: {"time": r["time"], "targets": curves[r["trajectory_id"]]}
        for r in rows
    }
    path.unlink()
    seal(path, value)


def _table(folder, name):
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_the_tables_change_nothing_in_the_run(finished, tmp_path):
    root, halves = finished
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    found = diagnose.diagnose(root / "packets", root / "out", tmp_path / "t", halves)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert found["behaviour"]["persistence, replay"]["fails"] == 4
    with pytest.raises(ValueError, match="use a new folder"):
        diagnose.diagnose(root / "packets", root / "out", tmp_path / "t", halves)
    for r in _table(tmp_path / "t", "objectives"):  # the recorded loss, a finer step
        coarse, fine = (float(r[f"objective_{k}"]) for k in ("as_fitted", "refined"))
        assert fine == pytest.approx(coarse, rel=0.2)
    sets = {(r["method"], r["fitted_on"]) for r in _table(tmp_path / "t", "time")}
    assert len(sets) == 2 * 3


def test_the_refined_objective_is_the_recorded_one_at_the_step_of_the_fit(finished):
    root, halves = finished
    done = sealed.Run(root / "packets", root / "out", halves)
    found = diagnose.Finished(done, next(iter(done.halves)))
    for r in diagnose.objective_rows(found, fine=done.settings.refine):
        assert r["objective_refined"] == pytest.approx(r["objective_as_fitted"], 1e-9)


def test_a_curve_that_breaks_its_constraint_earns_nothing(finished, tmp_path):
    """Its shape is right. The labels used to come from the numbers alone."""
    root = tmp_path / "copy"
    shutil.copytree(finished[0], root)
    names = release.opaque_ids(SYSTEMS["chemotaxis"])

    def exact(curves):
        pass

    def dips(curves):
        y = curves[names["train_step_100"]]["kinase_activity"]
        curves[names["train_step_100"]]["kinase_activity"] = [*y[:300], -0.2, *y[301:]]
        above = curves[names["train_sine_nu0p01"]]["kinase_activity"]
        curves[names["train_sine_nu0p01"]]["kinase_activity"] = [
            above[0],
            1.5,
            *above[2:],
        ]

    for subset in run.SUBSETS:
        _replace_forecast(root, "state_space", subset, exact)
        _replace_forecast(root, "linear", subset, dips)
    out = tmp_path / "t"
    found = diagnose.diagnose(root / "packets", root / "out", out, root / "halves.json")
    assert found["behaviour"]["state_space, replay"]["agrees"] == 4
    linear = found["behaviour"]["linear, replay"]
    assert (linear["agrees"], linear["unavailable"]) == (1, 3)
    assert linear["own level"] == {"unavailable": 2, "agrees": 1}
    marks = {(r["method"], r["invalid_runs"]) for r in _table(out, "behaviour")}
    assert ("state_space", "") in marks and len(marks) > 2
    rows = [r for r in _table(out, "behaviour") if r["method"] == "linear"]
    broken = {r["contrast"]: r["invalid_runs"] for r in rows if r["events"] == "replay"}
    assert broken["return"] == names["train_step_100"] and broken["rebound"] == ""
    errors = found["errors"]
    assert errors["state_space"]["replay"]["mean_over_systems"] == 0.0
    assert errors["linear"]["replay"]["valid"] == 15
    assert "mean_over_systems" not in errors["linear"]["replay"]  # withheld
    beyond = [r for r in _table(out, "ranges") if r["events"] == "replay"]
    (one,) = (r for r in beyond if r["method"] == "linear")
    assert (one["event"], one["samples"]) == (names["train_sine_nu0p01"], "1")
    assert one["valid_under_the_stated_constraint"] == "True"
    assert errors["linear"]["replay"]["valid_beyond_range"] == 1


# -------------------------------------------------------------- the right sealed files
def _changed_seal(path, change):
    """Another content under an honest digest."""
    value = read_seal(path)
    change(value)
    path.unlink()
    seal(path, value)


def test_a_run_with_other_packets_halves_code_or_settings_is_refused(whole, tmp_path):
    root, halves, _ = whole
    assert sealed.Run(root / "packets", root / "out", halves).settings == QUICK
    out = tmp_path / "out"
    shutil.copytree(root / "out", out)
    record = json.loads(halves.read_text())
    record["halves"]["tank"]["A"]["fit"].pop()
    other = tmp_path / "halves.json"
    other.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="another run: its halves_sha256 differs"):
        sealed.Run(root / "packets", out, other)
    for part, value in (
        ("source_sha256", {"model.py": "0"}),
        ("settings", {"ridge": 1.0}),
        ("numpy", "1.0"),
        ("note", "x"),
    ):
        shutil.copy(root / "out" / "plan.json", out / "plan.json")
        _changed_seal(out / "plan.json", lambda v, p=part, x=value: v.update({p: x}))
        with pytest.raises((TypeError, ValueError), match=f"{part} differs|{part}"):
            sealed.Run(root / "packets", out, halves)


@pytest.mark.parametrize("wrong", ["another start", "another fit", "another file"])
def test_forecasts_are_used_only_with_the_fit_they_came_from(whole, tmp_path, wrong):
    """Seals agree in all three cases, but the parts do not belong together."""
    root, halves, _ = whole
    out = tmp_path / "out"
    shutil.copytree(root / "out", out)
    packet = json.loads(halves.read_text())["halves"]["tank"]["packet"]
    path = out / "forecasts" / "linear" / "all" / f"{packet}.json"
    job = run.Job(**read_seal(path)["fit"])
    if wrong == "another start":
        start = (job.start + 1) % run.REFITS
        _changed_seal(path, lambda v: v["fit"].update(start=start))
        words = "was not made with the chosen fit"
    elif wrong == "another fit":  # it would win with its smaller loss
        start = replace(job, start=(job.start + 1) % run.REFITS)
        _changed_seal(out / start.path, lambda v: v.update(loss=0.0))
        words = "was not made with the chosen fit"
    else:
        other = replace(job, start=(job.start + 1) % run.REFITS)
        (out / job.path).unlink()
        shutil.copy(out / other.path, out / job.path)
        words = "holds another fit"
    done = sealed.Run(root / "packets", out, halves)
    with pytest.raises(ValueError, match=words):
        done.issued(packet, "all", "linear")


def test_the_committed_list_names_one_fit_for_every_packet_and_model():
    """It fixes what the baseline may hand in for a study that is built later."""
    known, rows = run._halves(folds.REGISTERED), sealed.published()
    assert [(r["packet"], r["method"]) for r in rows] == [
        (p, m) for p in known for m in run.ARMS
    ]
    for r in rows:
        assert r["system"] == known[r["packet"]]["system"]
        folder = f"fits/{r['packet']}/all/{r['method']}"
        assert r["fit"].startswith(f"{folder}/z{r['latent']}_refit_start")
        assert len(r["sha256"]) == 64


def test_the_list_of_models_is_never_overwritten(whole, tmp_path, monkeypatch, capsys):
    """It used to be replaced by another run and then compared with itself."""
    root, halves, _ = whole
    done = sealed.Run(root / "packets", root / "out", halves)
    monkeypatch.setattr(sealed, "Run", lambda *_: done)
    committed = tmp_path / "models.csv"
    committed.write_text(sealed.MODELS.read_text())
    monkeypatch.setattr(sealed.published, "__defaults__", (committed,))

    def listed(place):
        words = ["models", "--packets", "p", "--run", "r", "--output", f"{place}"]
        monkeypatch.setattr("sys.argv", ["x", *words])
        issue.main()

    with pytest.raises(ValueError, match="already holds something else"):
        listed(committed)
    assert committed.read_text() == sealed.MODELS.read_text()
    listed(tmp_path / "new.csv")
    assert "NOT the committed list" in capsys.readouterr().out


def test_an_omitted_contrast_needs_every_run_but_the_undisturbed_one():
    found = {}
    for key, system in SYSTEMS.items():
        halves = folds.grouped(system)
        every = {e for events in halves.values() for e in events}
        for half, seen in halves.items():
            for c in diagnose.omitted_contrasts(system, every - set(seen)):
                assert (key, c.key) not in found  # never in both halves
                found[key, c.key] = half
                runs = (c.event, c.control, c.options.get("later", c.event))
                assert not {f"train_{n}" for n in runs} & set(seen) - {folds.ANCHOR}
    assert len(found) == 18
    lost = {
        (key, c.key) for key in SYSTEMS for c in clauses.CONTRASTS[key]
    } - found.keys()
    assert lost == {("A8", "scaling"), *((f"A{i}", "order") for i in range(1, 7))}


def test_the_tail_of_a_system_and_the_means_are_told_apart():
    def record(system, event, nmse, beyond=False):
        return {
            "system": system,
            "event": event,
            "events": "omitted",
            "status": "valid",
            "nmse": nmse,
            "raw_nmse": nmse,
            "fallback": False,
            "start_outside": False,
            "command_outside": False,
            "beyond_range": {"y": {}} if beyond else {},
        }

    scored = {m: [] for m in diagnose.METHODS}
    scored["state_space"] = [
        *(record("A1", f"e{i}", 0.1) for i in range(3)),
        record("A1", "worst", 0.7, beyond=True),
        record("A5", "e", 0.05),
        record("A3", "e", 0.9),
    ]
    rows = diagnose.error_rows(scored)
    (a1,) = (r for r in rows if r["system"] == "A1")
    assert (a1["worst_event"], a1["worst_nmse"]) == ("worst", 0.7)
    assert a1["mean_nmse"] == pytest.approx(0.25) and a1["median_nmse"] == 0.1
    assert a1["share_of_the_worst"] == pytest.approx(0.7)
    assert a1["mean_without_the_worst"] == pytest.approx(0.1)
    assert (a1["valid"], a1["valid_beyond_range"]) == (4, 1)
    found = diagnose.suite(rows)["state_space"]["omitted"]
    assert found["mean_over_systems"] == pytest.approx((0.25 + 0.05 + 0.9) / 3)
    assert found["median_system"] == pytest.approx(0.25)
    assert found["families"] == 2  # A1 and A5 share one
    assert found["mean_over_families"] == pytest.approx((0.15 + 0.9) / 2)
    assert found["three_largest"][0] == "A3"


# ------------------------------------------------------------ forecasts of new requests
def test_the_sealed_fits_forecast_new_requests_without_a_fit(whole, tmp_path):
    """The invented study asks for events that the small run has never seen."""
    root, halves, _ = whole
    study = tmp_path / "study"
    invented_example.build(study)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    listed = sealed.models(sealed.Run(root / "packets", root / "out", halves))
    assert {(r["system"], r["method"]) for r in listed} == {
        (s, m) for s in ("tank", "rod") for m in run.ARMS
    }
    for r in listed:
        fit = read_seal(root / "out" / r["fit"])
        assert fit["job"]["fold"] is None and fit["job"]["subset"] == "all"
        assert r["sha256"] == release.file_sha256(root / "out" / r["fit"])
        assert len(fit["fitting_events"]) == 4  # all training events of the packet
    models = tmp_path / "models.csv"
    issue._csv(models, listed)
    places = study, root / "out", tmp_path / "hand-ins", halves
    with pytest.raises(ValueError, match="lists another fit of state_space for tank"):
        issue.forecast(*places)  # the committed list belongs to another run
    assert not (tmp_path / "hand-ins").exists()
    rows = issue.forecast(*places, models)
    assert len(rows) == 2 * 3 and all(r["valid"] == r["requested"] for r in rows)
    shutil.copytree(study, tmp_path / "part")
    next((tmp_path / "part" / "requests").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="the handout holds no request for packet_"):
        issue.forecast(tmp_path / "part", *places[1:2], tmp_path / "x", halves, models)
    assert not (tmp_path / "x").exists()
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert issue.forecast(*places, models) == rows
    cases, _ = load(study)
    for case in cases:
        errors = {}
        for method in issue.METHODS:
            path = tmp_path / "hand-ins" / method / f"{case.packet}.json"
            found = check_file(case.key.contract, path, case.packet, method)
            scored = accuracy.system_records(
                case.system, case.key, found, case.fitting, case.primary
            )
            errors[method] = accuracy.summarize(scored)["all"]["nmse"]
        assert errors["linear"] < 0.01 < errors["persistence"]  # both laws are linear


def test_the_adapter_sees_starts_and_inputs_only(tmp_path):
    """Its events hold the declared start at every time, never a true value."""
    invented_example.build(tmp_path)
    path = next((tmp_path / "requests").glob("*.json"))
    request = read_seal(path)
    fitted, _ = run._packet(tmp_path / "packets", path.stem)
    task = release.read_learner(tmp_path / "packets" / path.stem).task
    contract = Contract.from_request(request, task)
    events = issue._events(request, contract, fitted)
    assert np.array_equal(
        events.outputs, np.broadcast_to(events.outputs[:, :, :1], events.outputs.shape)
    )
    # The model knows time as a share of the run, so a longer run would be stretched.
    late = replace(contract, clocks={k: v * 1.5 for k, v in contract.clocks.items()})
    with pytest.raises(ValueError, match="another clock than the training runs"):
        issue._events(request, late, fitted)
    with pytest.raises(ValueError, match="other outputs than the model has"):
        other = replace(fitted, domains=("x",) * len(fitted.domains))
        issue._events(request, contract, other)
    source = Path(issue.__file__).read_text()
    assert "answers" not in source and "holdout" not in source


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
    assert "diagnose" not in used  # the tables come after the run and decide nothing
    for private in ("holdout", "consequences", "systems", "simulate import", "answers"):
        assert f"expansion.{private}" not in used and f"import {private}" not in used
