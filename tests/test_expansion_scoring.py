"""Scoring of withheld consequences: invalid forecasts, edge cases and controls."""

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import consequences, scoring, simple_controls
from autoformalism.benchmarks.expansion.events import KNOTS, segments, training
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.scoring import (
    Claim,
    Component,
    Reading,
    Trace,
    score,
    tally,
)
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
from tests.expansion_runs import held, trained

T = np.arange(KNOTS) / 5.0  # the A1 clock: 0.2 time units per knot
TAIL = np.arange(KNOTS) >= 120  # the input has returned
PULSE = (np.arange(KNOTS) >= 80) & ~TAIL
OWN = {"baseline": "pre_pulse"}


def _bump(center, width, size):
    return size * np.exp(-(((T - center) / width) ** 2))


def _claim(*components):
    return Claim("c", "s", "event", "y", components, control="control")


AFTEREFFECT = _claim(
    Component("size", "aftereffect_size", options=OWN),
    Component("time", "aftereffect_time", "factor", "time", 0.2, OWN, "size"),
    Component("recovery", "recovery_time", "factor", "time", 0.2, OWN, "size"),
    Component("contrast", "aftereffect_size", options={"baseline": "control"}),
)
TRUTH = 1 + 1.0 * PULSE + _bump(31, 3, -0.4) * TAIL


def _reference(event=TRUTH, control=None, sd=1.0):
    control = np.ones(KNOTS) if control is None else control
    return Trace(T, event, control, ((80, 120),), sd)


def _submit(event, control=None, time=T):
    control = np.ones(KNOTS) if control is None else control
    return {
        "event": {"time": time, "targets": {"y": event}},
        "control": {"time": time, "targets": {"y": control}},
    }


def _outcomes(claim, reference, forecast, simple=None):
    simple = reference.event + 0.2 * TAIL if simple is None else simple
    rows = score(claim, reference, forecast, simple, 2.0)
    return {r["component"]: r["outcome"] for r in rows}


# ----------------------------------------------- the synthetic probes of the review
@pytest.mark.parametrize(
    "forecast",
    [
        {},
        None,
        {"event": _submit(TRUTH)["event"]},
        {"event": None, "control": _submit(TRUTH)["control"]},
        _submit(np.full(KNOTS, np.inf)),
        _submit(np.where(T == 7, np.nan, TRUTH)),
        _submit(TRUTH, np.full(KNOTS, np.nan)),
        _submit(TRUTH[:-1]),
        _submit(TRUTH, time=T + 0.1),
        _submit(TRUTH[::2], time=T[::2]),
        {"event": {"failed": "solver"}, "control": _submit(TRUTH)["control"]},
        {"event": {"time": T, "targets": {"x": TRUTH}}, "control": {}},
        {"event": {"time": T, "targets": {"y": "text"}}, "control": {}},
        _submit([str(v) for v in TRUTH]),
        _submit([None, *TRUTH[1:]]),
        _submit([True] * KNOTS),
        _submit([[1.0], [1.0, 2.0]]),
        {"event": [1, 2], "control": 3},
    ],
)
def test_invalid_forecasts_are_failures_and_never_reuse_the_reference(forecast):
    rows = score(AFTEREFFECT, _reference(), forecast, TRUTH + 0.2 * TAIL, 2.0)
    assert {r["outcome"] for r in rows} == {"failure"}
    assert all(r["forecast"] is None and r["forecast_detail"] for r in rows)
    counts = tally(rows)
    assert counts["failure"] == counts["informative"] == counts["planned"] == 5
    assert counts["invalid_forecasts"] == 5


def test_a_dip_without_recovery_matches_in_size_only():
    flat = np.where(T > 31, TRUTH.min(), TRUTH)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(flat))
    assert found["recovery"] == "miss"
    assert found["size"] == "sign_only"  # the extreme lasts to the end of the window


def test_a_late_but_completed_dip_keeps_its_size_and_loses_recovery():
    slow = 1 + PULSE - 0.4 * TAIL * np.exp(-(((T - 31) / 90) ** 2))
    slow = np.where((T > 24) & (T < 31), 1 - 0.4 * (T - 24) / 7, slow)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(slow))
    assert found["size"] == "match" and found["recovery"] == "miss"


def test_a_minimum_cut_off_by_the_window_is_sign_only():
    falling = np.where(TAIL, 1 - 0.4 * (T - 24) / (T[-1] - 24), TRUTH)
    rows = score(AFTEREFFECT, _reference(), _submit(falling), TRUTH + 0.2 * TAIL, 2.0)
    size = rows[0]
    assert (size["forecast_status"], size["outcome"]) == ("censored", "sign_only")


@pytest.mark.parametrize(
    ("truth", "predicted", "status", "outcome"),
    [
        (-0.02, -0.02, "weak", "not_scored"),  # a weak reference supports no claim
        (-0.08, -0.04, "informative", "miss"),  # negligible, although the ratio is 0.5
        (-0.08, -0.06, "informative", "match"),
        (-0.40, 0.40, "informative", "miss"),
        (-0.40, -0.90, "informative", "sign_only"),
        (-0.40, 0.0, "informative", "miss"),
    ],
)
def test_size_rule_in_units_of_the_training_sd(truth, predicted, status, outcome):
    for sd in (1.0, 0.01):  # the same rule in any output unit
        a = 1 + sd * _bump(31, 3, truth) * TAIL
        b = 1 + sd * _bump(31, 3, predicted) * TAIL
        claim = _claim(Component("size", "aftereffect_size", options=OWN))
        row = score(claim, _reference(a, sd=sd), _submit(b), a, 2.0)[0]
        assert (row["reference_status"], row["outcome"]) == (status, outcome)
        assert row["negligible"] == pytest.approx(0.05 * sd)


def test_a_drifting_control_cannot_create_or_hide_the_dip():
    """Own-level and control-contrast readings are separate components."""
    drift = 1 + 0.4 * _bump(31, 3, 1.0)
    no_dip = np.where(TAIL, 1.0, TRUTH)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(no_dip, drift))
    assert found["size"] == "miss" and found["contrast"] == "match"
    hidden = 1 - 0.4 * _bump(31, 3, 1.0)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(TRUTH, hidden))
    assert found["size"] == "match" and found["contrast"] == "miss"


def test_absolute_and_own_baselines_differ_for_an_offset_output():
    """Crossing zero is judged on the output itself, not on a shifted level."""
    zero = _claim(Component("size", "aftereffect_size", options={"baseline": "zero"}))
    truth = TRUTH - 1
    offset = truth + 1.0
    control = np.zeros(KNOTS)
    reference = _reference(truth, control)
    found = _outcomes(zero, reference, _submit(offset, control + 1.0))
    assert found["size"] == "miss"
    own = _claim(Component("size", "aftereffect_size", options=OWN))
    assert _outcomes(own, reference, _submit(offset, control))["size"] == "match"


def test_sign_component_accepts_a_censored_reference_but_not_a_missing_sign():
    claim = _claim(
        Component("sign", "aftereffect_size", "sign", options=OWN | {"segment": 0})
    )
    falling = np.where(TAIL, 1 - 0.4 * (T - 24) / 7, TRUTH)
    reference = Trace(T, falling, np.ones(KNOTS), ((80, 120), (150, 200)), 1.0)
    row = score(claim, reference, _submit(falling), TRUTH, 2.0)[0]
    assert "end of the window" in row["reference_detail"]
    assert (row["reference_status"], row["outcome"]) == ("informative", "match")
    above = np.where(TAIL, 1 + 0.4 * (T - 24) / 7, TRUTH)
    assert score(claim, reference, _submit(above), TRUTH, 2.0)[0]["outcome"] == "miss"


# --------------------------------------------------------------------------- peaks
PEAKS = _claim(
    Component("delay", "peak_delay", "factor", "time", 2.0),
    Component("rise", "rise_after_release"),
)


def _peak(center, size=1.0, width=8):
    return _bump(center, width, size)


def _peaked(delay=30, size=1.0):
    return _reference(_peak(50 + delay, size), _peak(50))


def test_delay_and_rise_are_scored_separately():
    reference = _peaked()
    assert _outcomes(PEAKS, reference, _submit(_peak(80), _peak(50))) == {
        "delay": "match",
        "rise": "match",
        scoring.RESPONSE: "match",
    }
    flat = _peak(80, 0.03)  # right delay, no meaningful rise
    found = _outcomes(PEAKS, reference, _submit(flat, _peak(50)))
    assert found["delay"] == "match" and found["rise"] == "miss"


@pytest.mark.parametrize(
    ("event", "control", "detail"),
    [
        (np.exp(-T), _peak(50), "no event peak"),
        (np.zeros(KNOTS), _peak(50), "no event peak"),
        (_peak(80), np.exp(-T), "no control peak"),
        (_peak(80), np.linspace(0, 1, KNOTS), "control peak at the end"),
        (_peak(60) + _peak(100), _peak(50), "tied"),
        (_peak(80), _peak(30) + _peak(70), "tied"),
    ],
)
def test_missing_flat_tied_and_boundary_peaks_have_no_delay(event, control, detail):
    rows = score(PEAKS, _peaked(), _submit(event, control), _peak(70), 2.0)
    assert (
        rows[0]["forecast_status"] == "absent" and detail in rows[0]["forecast_detail"]
    )
    assert rows[0]["outcome"] == "miss"
    reference = _reference(event, control)
    status = score(PEAKS, reference, _submit(event, control), _peak(70), 2.0)[0]
    assert status["reference_status"] == "absent" and status["outcome"] == "not_scored"


def test_a_peak_pushed_beyond_the_horizon_is_sign_only():
    rising = np.linspace(0, 1, KNOTS) ** 3
    rows = score(PEAKS, _peaked(), _submit(rising, _peak(50)), _peak(70), 2.0)
    assert rows[0]["forecast_status"] == "censored"
    assert rows[0]["outcome"] == "sign_only"


# ------------------------------------------------------------------------- settling
def test_an_unsettled_level_with_the_right_mean_fails_the_settling_test():
    options = {"window_knots": (350, 450)}
    claim = _claim(
        Component("level", "window_mean", options=options),
        Component(
            "settled",
            "unsteadiness",
            "holds",
            "fraction",
            1.0,
            options | consequences.RAMP_LIMITS,
            "level",
        ),
    )
    truth = np.where(np.arange(KNOTS) >= 80, 0.3, 1.0)
    reference = Trace(T, truth, np.ones(KNOTS), ((80, KNOTS),), 1.0)
    wave = truth + 0.4 * np.sin(2 * np.pi * np.arange(KNOTS) / 50) * (T > 60)
    slope = truth + np.where(T > 60, (T - 79.9) * 0.02, 0)
    for forecast in (wave, slope):
        found = _outcomes(claim, reference, _submit(forecast), truth + 0.1)
        assert found["level"] == "match" and found["settled"] == "miss"
    assert _outcomes(claim, reference, _submit(truth), truth)["settled"] == "match"


# ------------------------------------------------------------ denominators and designs
def test_tally_keeps_the_design_denominator():
    good = score(AFTEREFFECT, _reference(), _submit(TRUTH), TRUTH + 0.2 * TAIL, 2.0)
    bad = score(AFTEREFFECT, _reference(), {}, TRUTH + 0.2 * TAIL, 2.0)
    weak = score(AFTEREFFECT, _reference(np.ones(KNOTS)), {}, np.ones(KNOTS), 2.0)
    counts = tally([*good, *bad, *weak])
    assert counts["planned"] == 15 and counts["informative"] == 10
    assert counts["match"] == 5 and counts["failure"] == 5
    assert counts["invalid_forecasts"] == 10  # visible even where nothing is scored
    broken = [dict(good[0], outcome="not_scored")]
    with pytest.raises(ValueError, match="do not add up"):
        tally(broken)


def _score_design(key, law, submitted):
    system, rows = SYSTEMS[key], development(SYSTEMS[key])
    lookup = {e.event_id: e for e in rows}
    records = []
    for claim in consequences.claims(system):
        sd = float(trained(key, law).outputs[claim.output].std())
        ref = consequences.reference(system, claim, held(key, law), rows, sd)
        control = simple_controls.forecast(
            system, claim, lookup[claim.event], trained(key, law), training(system)
        )
        simple = control[claim.event]["targets"][claim.output]
        records += [
            r | {"claim": claim.key}
            for r in score(claim, ref, submitted(claim, control), simple, system.scale)
        ]
    return records


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("key", SYSTEMS)
def test_the_true_system_passes_and_no_reference_is_cut_off(key, law):
    run = held(key, law)

    def truth(claim, _):
        return {
            i: {
                "time": run.time,
                "targets": {claim.output: run.output(claim.output, i)},
            }
            for i in (claim.event, claim.control)
        }

    counts = tally(_score_design(key, law, truth))
    assert counts["match"] == counts["informative"]
    assert counts["censored"] == counts["absent"] == 0


def test_a_control_without_any_model_never_beats_itself():
    """Scaling passes most feature checks, so features alone show no discovery."""
    features = passed = 0
    for key in ("A1", "A5", "A7"):
        rows = _score_design(key, "canonical", lambda claim, control: control)
        response = [r for r in rows if r["component"] == scoring.RESPONSE]
        assert all(r["outcome"] in ("miss", "not_scored") for r in response)
        rest = [r for r in rows if r["component"] != scoring.RESPONSE]
        features += sum(r["reference_status"] == "informative" for r in rest)
        passed += sum(r["outcome"] == "match" for r in rest)
    assert passed / features > 0.8


def test_the_response_needs_a_clear_improvement_over_the_simple_control():
    simple = TRUTH + 0.4 * TAIL
    for factor, expected in (
        (0.0, "match"),
        (0.49, "match"),
        (0.8, "sign_only"),
        (1, "miss"),
    ):
        found = _outcomes(
            AFTEREFFECT, _reference(), _submit(TRUTH + factor * 0.4 * TAIL), simple
        )
        assert found[scoring.RESPONSE] == expected
    exact = TRUTH + 0.04 * TAIL  # the control is already as good as a measurement
    rows = score(AFTEREFFECT, _reference(), _submit(TRUTH), exact, 2.0)
    assert (rows[-1]["reference_status"], rows[-1]["outcome"]) == ("weak", "not_scored")


def test_the_review_scaling_example_is_reproduced():
    """Doubling the half pulse gives the full-pulse dip within 0.002 training SD."""
    run = trained("A1")
    y = {n: run.output("ADP", f"train_{n}") for n in ("pulse_p0p5", "pulse_p1", "zero")}
    sd = run.outputs["ADP"].std()
    full, half = y["pulse_p1"] - y["zero"], 2 * (y["pulse_p0p5"] - y["zero"])
    assert abs(full[120:].min() - half[120:].min()) / sd < 0.002
    assert np.linalg.norm(half - full) / np.linalg.norm(full) == pytest.approx(
        0.219, abs=1e-3
    )


def test_interrupted_rivalry_event_supports_the_sign_only():
    system = SYSTEMS["A7"]
    rows = {e.event_id: e for e in development(system)}
    e = rows["test_delayed_multi_pulse"]
    assert segments(system, e, rows["control_rest"]) == [(350, 450), (480, 580)]
    claims = {c.key: c for c in consequences.claims(system)}
    parts = claims["interrupted_aftereffect"].components
    assert [c.rule for c in parts] == ["sign"]
    full = claims["aftereffect"]
    isolated = segments(system, rows[full.event], rows[full.control])
    assert len(isolated) == 1 and KNOTS - isolated[0][1] > 300
    assert {c.key for c in full.components} >= {"aftereffect_size", "recovery_time"}


def test_every_component_names_a_shared_measure_and_sentences_stay_private():
    from autoformalism.benchmarks.expansion.text import prompt

    for system in SYSTEMS.values():
        rows = {e.event_id for e in development(system)}
        for claim in consequences.claims(system):
            assert {claim.event, claim.control} <= rows
            assert all(c.measure in scoring.MEASURES for c in claim.components)
            for naming in ("named", "anonymous", "renamed"):
                assert claim.sentence not in prompt(system, naming, "hard")


def test_recovery_reports_a_horizon_that_ends_too_early():
    late = 1 + PULSE + _bump(100, 3, -0.4) * TAIL
    reading = scoring.recovery_time(_reference(late), OWN)
    assert reading.status == "censored" and reading.value is not None
    assert Reading(1.0).status == "complete"
