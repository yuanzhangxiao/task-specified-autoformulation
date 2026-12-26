"""Benchmark expansion: provenance, laws, schedules and training-only checks."""

import ast
import json
import math
import operator
from hashlib import sha256

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.expansion import qualify
from autoformalism.benchmarks.expansion.events import (
    Event,
    comparison,
    event_knots,
    seconds_shape,
    segments,
    step,
    template_shape,
    training,
    validate,
)
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.release import training_sd
from autoformalism.benchmarks.expansion.simulate import (
    CHECK,
    initial_state,
    integrate,
)
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, modulator
from tests.expansion_runs import held, trained

EQUILIBRIUM = [k for k, s in SYSTEMS.items() if s.equilibrium_preparation]
MULTIPLIER = ["A1", "A2", "A4", "A5", "A6", "A7", "chemotaxis"]


# --------------------------------------------------------------- science and sources
def _evaluate(expression, names):
    """Evaluate a source expression with a small allowlist. No eval."""
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }

    def walk(node):
        if isinstance(node, ast.BinOp):
            return binary[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.Call) and node.func.id in ("sin", "exp"):
            return getattr(math, node.func.id)(walk(node.args[0]))
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(ast.dump(node))

    return walk(ast.parse(expression.strip().replace("^", "**"), mode="eval").body)


@pytest.mark.parametrize("key", [k for k in SYSTEMS if k != "chemotaxis"])
def test_documented_source_form_equals_the_implemented_law(key):
    """A wrong state index in the provenance or in the code fails here."""
    system, rng = SYSTEMS[key], np.random.default_rng(3)
    record = system.provenance
    for _ in range(20):
        x = rng.uniform(0.1, 2.0, len(system.states))
        u = rng.uniform(0.5, 2.0, len(system.inputs))
        names = dict(record["adapted_constants"])
        names |= {f"x_{i}": v for i, v in enumerate(x)}
        names |= {f"u_{i}": v for i, v in enumerate(u)}
        expected = [_evaluate(e, names) for e in record["adapted"].split("|")]
        found = system.rhs(x[:, None], u[:, None], "canonical")[:, 0]
        assert np.allclose(found, expected, rtol=1e-13, atol=1e-13)


def test_reviewed_source_corrections_are_recorded():
    a1, a2 = (SYSTEMS[k].provenance for k in ("A1", "A2"))
    assert a1["original"].endswith("c_1 - c_0 * x_0 - x_0^2 * x_1")
    assert "- c_0 * x_1 - x_0^2 * x_1" in a1["adapted"]
    assert "state index" in a1["corrections"][0]
    assert "ClO2 concentration" in a2["original_labels"]
    assert "chlorite" in a2["corrections"][0]
    names = [q.key for q in SYSTEMS["A2"].states]
    assert names == ["iodide", "chlorite"] and SYSTEMS["A2"].easy == tuple(names)
    assert "Milonni" in SYSTEMS["A6"].provenance["source"]
    assert SYSTEMS["A6"].provenance["odebench_entry"] is None


def test_josephson_current_keeps_one_reference_scale_across_laws():
    system = SYSTEMS["A3"]
    assert "fixed reference current" in system.inputs[0].description
    phase = np.linspace(0, np.pi, 100001)
    assert system.supercurrent(phase, "canonical").max() == pytest.approx(1.0)
    assert system.supercurrent(phase, "changed").max() == pytest.approx(
        1.1365, abs=1e-4
    )
    period = phase + 2 * np.pi
    assert np.allclose(
        system.supercurrent(phase, "changed"), system.supercurrent(period, "changed")
    )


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
    slope = (modulator(2.0 + h, 2.0, 0.4) - modulator(2.0 - h, 2.0, 0.4)) / (2 * h)
    assert abs(slope) < 1e-9
    low, high = modulator(-50.0, 2.0, 0.4), modulator(50.0, 2.0, 0.4)
    assert 0.65 - 1e-12 <= low < high <= 1.35 + 1e-12


@pytest.mark.parametrize("law", LAWS)
def test_seir_conserves_population_and_stays_nonnegative(law):
    for run in (trained("A8", law), held("A8", law)):
        assert np.abs(run.states.sum(axis=0) - 1).max() < 1e-9
        assert SYSTEMS["A8"].valid(run.states).all()


# ------------------------------------------------------------------------ schedules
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


@pytest.mark.parametrize("key", SYSTEMS)
def test_every_comparison_label_is_true_for_knots_and_starts(key):
    system = SYSTEMS[key]
    for rows in (training(system), development(system)):
        lookup = {e.event_id: e for e in rows}
        for e in rows:
            if not e.control:
                continue
            c = lookup[e.control]
            found = comparison(system, e, c)
            assert found["contrast"] == e.contrast
            different = np.any(event_knots(system, e) != event_knots(system, c), axis=1)
            if e.contrast == "single_input":
                assert different.sum() == 1 and e.shift == c.shift
            elif e.contrast == "joint_inputs":
                assert different.sum() == 2 and e.shift == c.shift
            else:
                assert different.sum() == 0 and e.shift != c.shift


def test_rivalry_background_pulses_form_two_complete_factorials():
    """Same other-eye history as the control, same direction and timing as the plain."""
    system = SYSTEMS["A7"]
    u = {e.event_id: event_knots(system, e) for e in training(system)}
    rows = {e.event_id: e for e in training(system)}
    for own, plain, event, background in (
        (0, "left_pulse_p1", "left_pulse_on_right_step", "right_step_p1"),
        (1, "right_pulse_m1", "right_pulse_on_left_step", "left_step_m0p75"),
    ):
        plain, event, background = (f"train_{n}" for n in (plain, event, background))
        assert rows[event].control == background
        assert np.array_equal(u[event][1 - own], u[background][1 - own])
        assert not np.array_equal(u[event][1 - own], u["train_zero"][1 - own])
        assert np.array_equal(u[event][own], u[plain][own])
        assert np.array_equal(u[background][own], u["train_zero"][own])


def test_a_mislabelled_comparison_is_refused():
    system = SYSTEMS["A7"]
    zero = Event("train_zero", "train", ({"kind": "constant"},) * 2)
    both = (step(8, 1), {"kind": "constant", "value": 0.5})
    wrong = Event("train_x", "train", both, (), "train_zero", "single_input")
    with pytest.raises(ValueError, match="joint_inputs"):
        validate(system, [zero, wrong])
    unmatched = Event("train_y", "train", both, (("left_percept", 0.5),), "train_zero")
    with pytest.raises(ValueError, match="starts and inputs both differ"):
        comparison(system, unmatched, zero)
    with pytest.raises(ValueError, match="missing"):
        validate(system, [Event("train_z", "train", both, (), "gone", "joint_inputs")])


def test_joint_schedules_state_how_long_one_input_varies_alone():
    system = SYSTEMS["A7"]
    rows = {e.event_id: e for e in training(system)}
    zero = rows["train_zero"]
    first = comparison(system, rows["train_alternating_pulses"], zero)
    assert first["changed_inputs"] == ["left_stimulus", "right_stimulus"]
    assert first["single_input_until_knot"] == 319  # the ramp starts after this knot
    assert segments(system, rows["train_alternating_pulses"], zero) == [
        (80, 200),
        (320, 440),
    ]
    opposed = comparison(system, rows["train_opposed_step"], zero)
    assert opposed["single_input_until_knot"] is None


# ---------------------------------------------------------------------- integration
def test_training_does_not_depend_on_any_other_event():
    """The reviewed version changed all nine digests when training was rebuilt alone."""
    for key in ("A1", "chemotaxis"):
        system = SYSTEMS[key]
        rows = training(system)
        mixed = integrate(system, "canonical", [*development(system)[:4], *rows])
        alone = trained(key)
        for name in alone.event_ids:
            for k in system.hard:
                assert np.array_equal(alone.output(k, name), mixed.output(k, name))
        single = integrate(system, "canonical", [rows[3]])
        assert np.array_equal(
            single.states[:, 0], alone.states[:, alone.column(rows[3].event_id)]
        )


def test_reference_solvers_agree():
    system = SYSTEMS["A2"]
    b = integrate(system, "canonical", training(system), CHECK).outputs["iodide"]
    a = trained("A2").outputs["iodide"]
    assert np.abs(a - b).max() / a.std() < 1e-7


def test_separate_transcription_reproduces_glycolysis_reference():
    """A second, independently written right-hand side and loop over knot intervals."""
    system = SYSTEMS["A1"]
    run = trained("A1")
    names = ("train_pulse_p1", "train_initial_output_b")
    for e in (e for e in training(system) if e.event_id in names):
        u = event_knots(system, e)[0]
        state = initial_state(system, "canonical", e)
        out = [state[0]]
        for i in range(600):
            t0, t1 = run.time[i], run.time[i + 1]

            def f(t, y, i=i, t0=t0, t1=t1, u=u):
                b = u[i] + (t - t0) / (t1 - t0) * (u[i + 1] - u[i])
                adp, f6p = y
                return [
                    -adp + 0.15 * f6p + adp * adp * f6p,
                    b - 0.15 * f6p - adp * adp * f6p,
                ]

            state = solve_ivp(
                f, (t0, t1), state, method="Radau", rtol=1e-10, atol=1e-12
            ).y[:, -1]
            out.append(state[0])
        assert np.abs(np.array(out) - run.output("ADP", e.event_id)).max() < 1e-7


def test_coarse_fixed_steps_fail_on_respiration_but_converge_when_refined():
    system = SYSTEMS["A4"]
    rows = [
        e for e in training(system) if e.event_id in ("train_zero", "train_pulse_m1")
    ]
    run = integrate(system, "canonical", rows)
    sd = training_sd(system, trained("A4"))
    error = qualify.step_error(system, "canonical", run, rows, sd)
    coarse = error["1_steps_per_sample"]
    assert coarse is None or coarse > 0.5
    assert error["16_steps_per_sample"] < 1e-3


def test_dropping_input_knots_changes_the_experiment():
    system = SYSTEMS["A1"]
    rows = [e for e in training(system) if e.event_id == "train_pulse_p1"]
    run = integrate(system, "canonical", rows)
    gap = qualify.coarse_forcing(
        system, "canonical", run, rows, training_sd(system, trained("A1"))
    )
    assert gap["stride_4_max_error_sd"] > 0.1


# -------------------------------------------------------------- observed-only checks
@pytest.mark.parametrize(
    ("key", "gap", "power"),
    [
        ("A1", -0.201101847, 1.0),
        ("A2", -0.0713135409, 1.0),
        ("A3", -0.421467368, 1.0),
        ("A4", -0.581261175, 0.3283079),
        ("A5", -0.0483652738, 0.7521114),
        ("A6", -0.029201419, 0.5031045),
    ],
)
def test_order_reversal_matches_the_independent_audits(key, gap, power):
    system, run = SYSTEMS[key], trained(key)
    result = qualify.observed_only(system, run, training_sd(system, run))
    assert result["minimum_gap"] == pytest.approx(gap, rel=1e-6)
    assert result["power"]["5%_stride1"] == pytest.approx(power, abs=1e-6)
    assert result["reversed"]


def test_two_percepts_reverse_their_order_after_the_pulse_returns():
    """The review's finding in output units, at the new pulse time, with its limits."""
    system, run = SYSTEMS["A7"], trained("A7")
    audit = {  # output units, 0 and 3 time units after the pulse has returned
        "left_percept": (0.08975669222479177, -0.03981556895155829),
        "right_percept": (-0.012879179379437049, 0.012087616546328166),
    }
    for key, expected in audit.items():
        gap = run.output(key, "train_left_pulse_p1") - run.output(key, "train_zero")
        assert gap[[360, 390]] == pytest.approx(expected, abs=1e-12)
    result = qualify.observed_only(system, run, training_sd(system, run))
    assert result["reversed"] and "No adaptation state" in result["not_excluded"]
    assert "future prespecified check" in result["power_kind"]
    u = run.inputs[:, [run.column(n) for n in ("train_left_pulse_p1", "train_zero")]]
    assert np.array_equal(u[:, 0, 360:], u[:, 1, 360:])


def test_activity_overshoots_after_attractant_is_removed():
    system, run = SYSTEMS["chemotaxis"], trained("chemotaxis")
    result = qualify.observed_only(system, run, training_sd(system, run))
    assert result["attractant_never_below_control"] and result["reversed"]
    assert result["difference_later_sd"][0] > 1.0


def test_rivalry_law_change_is_reported_as_localized():
    system = SYSTEMS["A7"]
    effect = qualify.changed_effect(system, trained("A7", "changed"), trained("A7"))
    assert effect["events_peak_above_0.1"] == 9
    assert effect["events_rms_above_0.1"] == 0
    assert effect["strength"] == "localized"


def test_training_report_has_no_held_out_content():
    text = json.dumps(qualify.training_report(SYSTEMS["A5"], "changed"))
    names = [e.event_id for e in development(SYSTEMS["A5"])]
    assert not any(name in text for name in names)
    assert json.loads(text)["future_schedules_used"] == 0


def test_reviewed_training_schedules_are_unchanged_outside_rivalry():
    """Only A7 was amended. The digest pins the schedules the review accepted."""
    rows = {
        k: [e.as_json()["shapes"] for e in training(s)]
        for k, s in SYSTEMS.items()
        if k != "A7"
    }
    digest = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    assert digest[:16] == "3c0dc87e6a60c7e0"
