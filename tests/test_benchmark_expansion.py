"""Development generator for the benchmark expansion: conventions, laws and exports."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.expansion import consequences
from autoformalism.benchmarks.expansion.candidates import project_replay
from autoformalism.benchmarks.expansion.events import (
    events,
    input_knots,
    seconds_shape,
    template_shape,
)
from autoformalism.benchmarks.expansion.qualify import observed_only
from autoformalism.benchmarks.expansion.release import (
    formal_reading,
    prompt,
    public_split,
    training_sd,
    write_example,
)
from autoformalism.benchmarks.expansion.simulate import CHECK, initial_states, integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, modulator
from autoformalism.research.formal_task import Task

EQUILIBRIUM = [k for k, s in SYSTEMS.items() if s.equilibrium_preparation]
MULTIPLIER = ["A1", "A2", "A4", "A5", "A6", "A7", "chemotaxis"]


@pytest.mark.parametrize("key", SYSTEMS)
def test_manifest_has_frozen_splits_and_matched_controls(key):
    rows = events(SYSTEMS[key])
    ids = [e.event_id for e in rows]
    assert len(ids) == len(set(ids))
    assert [
        sum(e.split == s for e in rows) for s in ("train", "validation", "test")
    ] == [16, 4, 6]
    assert all(e.control in ids for e in rows if e.control)
    assert all(e.event_id.startswith(e.split + "_") for e in rows)


def test_pulse_knots_keep_corners_on_grid_and_area():
    shape = template_shape({"kind": "pulse", "start": 8, "end": 12, "amplitude": 1.0})
    assert (shape[79], shape[80], shape[119], shape[120]) == (0.0, 1.0, 1.0, 0.0)
    assert np.trapezoid(shape, np.arange(601) / 10) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        template_shape({"kind": "pulse", "start": 8.05, "end": 12, "amplitude": 1.0})


def test_attractant_steps_are_one_second_ramps():
    shape = seconds_shape(
        {"kind": "levels", "levels": [[0, 0.0], [60, 20.0], [120, 0.0]]}
    )
    assert (shape[59], shape[60], shape[119], shape[120]) == (0.0, 20.0, 20.0, 0.0)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("key", EQUILIBRIUM)
def test_preparation_is_a_stable_equilibrium(key, law):
    system = SYSTEMS[key]
    u = np.asarray(system.nominal, float)
    x = system.preparation(law)
    assert np.abs(system.rhs(x[:, None], u[:, None], law)).max() < 1e-12
    assert np.linalg.eigvals(system.jacobian(x, u, law)).real.max() < 0


@pytest.mark.parametrize("key", MULTIPLIER)
def test_changed_law_keeps_operating_point_and_local_dynamics(key):
    system = SYSTEMS[key]
    u = np.asarray(system.nominal, float)
    x = system.preparation("canonical")
    assert np.allclose(system.preparation("changed"), x, rtol=0, atol=1e-12)
    assert np.allclose(
        system.jacobian(x, u, "changed"), system.jacobian(x, u, "canonical"), atol=1e-6
    )


def test_modulator_has_unit_value_and_zero_slope_at_center():
    h = 1e-5
    assert modulator(2.0, 2.0, 0.4) == 1.0
    assert (
        abs(modulator(2.0 + h, 2.0, 0.4) - modulator(2.0 - h, 2.0, 0.4)) / (2 * h)
        < 1e-9
    )
    assert (
        0.65 - 1e-12
        <= modulator(-50.0, 2.0, 0.4)
        < modulator(50.0, 2.0, 0.4)
        <= 1.35 + 1e-12
    )


@pytest.mark.parametrize("law", LAWS)
def test_seir_conserves_population_and_stays_nonnegative(law):
    system = SYSTEMS["A8"]
    run = integrate(system, law, events(system))
    assert np.abs(run.states.sum(axis=0) - 1).max() < 1e-9
    assert system.valid(run.states).all()


def test_reference_solvers_agree():
    system = SYSTEMS["A2"]
    rows = events(system)
    a, b = (
        integrate(system, "canonical", rows),
        integrate(system, "canonical", rows, CHECK),
    )
    sd = training_sd(system, a, rows)["iodide"]
    assert np.abs(a.outputs["iodide"] - b.outputs["iodide"]).max() / sd < 1e-7


def test_separate_transcription_reproduces_glycolysis_reference():
    """A second, independently written right-hand side and loop over knot intervals."""
    system = SYSTEMS["A1"]
    rows = [
        e
        for e in events(system)
        if e.event_id in ("train_pulse_p1", "train_initial_output_b")
    ]
    run = integrate(system, "canonical", rows)
    u = input_knots(system, rows)
    x0 = initial_states(system, "canonical", rows)
    for j in range(len(rows)):
        state, out = x0[:, j].copy(), [x0[0, j]]
        for i in range(600):
            t0, t1 = run.time[i], run.time[i + 1]

            def f(t, y, i=i, j=j, t0=t0, t1=t1):
                b = u[0, j, i] + (t - t0) / (t1 - t0) * (u[0, j, i + 1] - u[0, j, i])
                adp, f6p = y
                return [
                    -adp + 0.15 * f6p + adp * adp * f6p,
                    b - 0.15 * f6p - adp * adp * f6p,
                ]

            state = solve_ivp(
                f, (t0, t1), state, method="Radau", rtol=1e-10, atol=1e-12
            ).y[:, -1]
            out.append(state[0])
        assert np.abs(np.array(out) - run.outputs["ADP"][j]).max() < 1e-7


@pytest.mark.parametrize(
    ("key", "naming"), [("A1", "named"), ("chemotaxis", "anonymous"), ("A7", "named")]
)
def test_export_round_trip_through_project_simulator(key, naming):
    system = SYSTEMS[key]
    rows = events(system)
    run = integrate(system, "canonical", rows)
    split = public_split(system, run, rows, "train", "hard", naming)
    reloaded = type(split).model_validate_json(split.model_dump_json())
    result = project_replay(system, "canonical", "hard", naming, reloaded)
    sd = training_sd(system, run, rows)
    assert not result["failed_rows"]
    assert (
        max(result["max_abs_difference"].values()) / min(sd[k] for k in system.hard)
        < 1e-5
    )


@pytest.mark.parametrize("key", SYSTEMS)
def test_formal_readings_validate_and_prompts_withhold_the_consequence(key):
    system = SYSTEMS[key]
    sentence = consequences.DEFINITIONS[key]["sentence"]
    for tier in ("hard", "easy"):
        for naming in ("named", "anonymous"):
            Task.model_validate(formal_reading(system, naming, tier))
            text = prompt(system, naming, tier)
            assert sentence not in text and "tanh" not in text
            assert (
                text.count("A. Task specification") == 1
                and "F. Required response" in text
            )
    anonymous = prompt(system, "anonymous", "hard")
    assert not any(
        q.key in anonymous for q in (*system.states, *system.inputs) if len(q.key) > 2
    )


def test_example_writer_refuses_a_changed_resume(tmp_path):
    system = SYSTEMS["A1"]
    first = write_example(tmp_path, system, {"percent": 0, "note": "a"})
    assert write_example(tmp_path, system, {"percent": 0, "note": "a"}) == first
    with pytest.raises(ValueError):
        write_example(tmp_path, system, {"percent": 0, "note": "b"})
    with pytest.raises(ValueError):
        write_example(tmp_path / "other", system, {"percent": 5})


def test_withheld_scoring_rule():
    reference = {"value": -1.0}
    assert consequences.score(reference, {"value": -0.8}) == "match"
    assert consequences.score(reference, {"value": -3.0}) == "sign_only"
    assert consequences.score(reference, {"value": 0.2}) == "miss"
    assert consequences.score(reference, {"value": 0.0}) == "miss"


@pytest.mark.parametrize(
    ("key", "gap"),
    [
        ("A1", -0.201101847),
        ("A2", -0.0713135409),
        ("A3", -0.421467368),
        ("A4", -0.581261175),
        ("A5", -0.0483652738),
        ("A6", -0.029201419),
    ],
)
def test_order_reversal_matches_the_independent_draft_audit(key, gap):
    system = SYSTEMS[key]
    rows = events(system)
    run = integrate(system, "canonical", rows)
    result = observed_only(system, run, training_sd(system, run, rows))
    assert result["minimum_gap"] == pytest.approx(gap, rel=1e-6)
    assert result["reversed"]
